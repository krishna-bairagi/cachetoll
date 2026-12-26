"""Non-executing Python AST prompt-cache taint linter with explicit BUSTS / MAYBE / UNKNOWN tiers.

Security invariant:
  Uses ONLY ``ast.parse()`` on raw source bytes — NEVER imports or executes target Python code!

Epistemic invariant:
  Findings are one-sided and tiered:
    - ``BUSTS``:   High-precision volatile source (``datetime.now()``, ``uuid.uuid4()``, ``time.time()``,
                   ``random.*``, unsorted ``set``) flowing into a cached prompt/system/tool prefix.
    - ``MAYBE``:   Probable cache instability (``json.dumps`` without ``sort_keys=True``, ``os.getenv`` /
                   ``os.environ[...]``).
    - ``UNKNOWN``: Dynamic/external prompt construction (``open().read()``, ``Path.read_text()``, ``eval``,
                   unparseable or unreadable files) that static AST analysis CANNOT prove cache-stable.
"""

from __future__ import annotations

import ast
import time
import tokenize
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

from cachetoll.models import LintFinding, LintReport, LintTier

_PROMPT_NAME_HINTS = (
    "prompt",
    "system_prompt",
    "system_msg",
    "sys_msg",
    "instruction",
    "tool_schema",
    "tools_prompt",
    "tools_json",
    "messages",
)

_PROMPT_FUNC_HINTS = (
    "prompt",
    "system",
    "instruction",
    "tools_schema",
    "tool_prompt",
    "agent_context",
)

_VOLATILE_CALLS: dict[str, str] = {
    "datetime.datetime.now": "datetime.now() changes every request, busting all downstream KV blocks.",
    "datetime.datetime.utcnow": "datetime.utcnow() changes every request, busting all downstream KV blocks.",
    "datetime.datetime.today": "datetime.today() changes every request, busting all downstream KV blocks.",
    "datetime.date.today": "date.today() rotates daily at midnight, invalidating long-TTL prefixes.",
    "time.time": "time.time() changes every millisecond, busting all downstream KV blocks.",
    "time.time_ns": "time.time_ns() changes every call, busting all downstream KV blocks.",
    "time.monotonic": "time.monotonic() changes every call, busting all downstream KV blocks.",
    "time.monotonic_ns": "time.monotonic_ns() changes every call, busting all downstream KV blocks.",
    "time.perf_counter": "time.perf_counter() changes every call, busting all downstream KV blocks.",
    "uuid.uuid4": "uuid.uuid4() generates a fresh nonce per request, busting all downstream KV blocks.",
    "uuid.uuid1": "uuid.uuid1() generates a fresh nonce per request, busting all downstream KV blocks.",
    "random.random": "random.random() injects nondeterminism into prompt prefix.",
    "random.randint": "random.randint() injects nondeterminism into prompt prefix.",
    "random.randrange": "random.randrange() injects nondeterminism into prompt prefix.",
    "random.uniform": "random.uniform() injects nondeterminism into prompt prefix.",
    "random.choice": "random.choice() injects nondeterminism into prompt prefix.",
    "random.sample": "random.sample() injects nondeterminism into prompt prefix.",
    "random.shuffle": "random.shuffle() injects nondeterminism into prompt prefix.",
    "random.getrandbits": "random.getrandbits() injects nondeterminism into prompt prefix.",
    "secrets.token_hex": "secrets.token_hex() injects fresh random bytes per call.",
    "secrets.token_urlsafe": "secrets.token_urlsafe() injects fresh random bytes per call.",
    "secrets.token_bytes": "secrets.token_bytes() injects fresh random bytes per call.",
    "os.urandom": "os.urandom() injects fresh random bytes per call.",
    "os.getpid": "os.getpid() varies across worker processes/replicas.",
    "socket.gethostname": "socket.gethostname() varies across replicas.",
}

# Short normalized rule suffix for clean stable rule IDs
_RULE_LABEL: dict[str, str] = {
    "datetime.datetime.now": "datetime.now",
    "datetime.datetime.utcnow": "datetime.utcnow",
    "datetime.datetime.today": "datetime.today",
    "datetime.date.today": "date.today",
}

_MAYBE_CALLS: dict[str, str] = {
    "os.getenv": "os.getenv() value may drift across replicas or deploys.",
    "os.environ.get": "os.environ.get() value may drift across replicas or deploys.",
}

_UNKNOWN_CALLS: dict[str, str] = {
    "eval": "Dynamic eval() cannot be statically proven cache-stable.",
    "exec": "Dynamic exec() cannot be statically proven cache-stable.",
}

_EXTERNAL_READ_METHODS = (
    "read_text",
    "read_bytes",
    "read",
    "readlines",
    "render",
)

_EXTERNAL_LOAD_CALLS = {
    "json.load": "External json.load() input cannot be statically proven cache-stable.",
    "yaml.safe_load": "External yaml.safe_load() input cannot be statically proven cache-stable.",
    "yaml.load": "External yaml.load() input cannot be statically proven cache-stable.",
}

_API_SINK_SUFFIXES = (
    "messages.create",
    "messages.stream",
    "messages.count_tokens",
    "completions.create",
)

_IGNORED_DIRS = {".venv", "venv", "__pycache__", ".git", "node_modules", "build", "dist"}

# (tier, rule_id, message, source_node)
_TaintItem = tuple[LintTier, str, str, ast.AST]


def _byte_col_to_char_col(line_text: str, byte_col: int) -> int:
    """Convert Python AST UTF-8 byte offset to exact 0-based Unicode character column."""
    if byte_col <= 0:
        return 0
    raw = line_text.encode("utf-8")
    prefix = raw[:byte_col]
    return len(prefix.decode("utf-8", errors="replace"))


def _raw_dotted_parts(node: ast.AST, *, depth: int = 0) -> list[str]:
    """Extract dotted name parts safely with recursion guard."""
    if depth > 32:
        return []
    parts: list[str] = []
    cur: ast.AST = node
    steps = 0
    while isinstance(cur, ast.Attribute) and steps < 32:
        parts.append(cur.attr)
        cur = cur.value
        steps += 1
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    elif isinstance(cur, ast.Call):
        inner = _raw_dotted_parts(cur.func, depth=depth + 1)
        if inner:
            parts.append(".".join(inner) + "()")
    parts.reverse()
    return parts


def _resolve_dotted_name(
    node: ast.AST,
    imports: dict[str, str],
    local_defs: set[str],
) -> str:
    parts = _raw_dotted_parts(node)
    if not parts:
        return ""
    head = parts[0]
    if head in local_defs:
        return ".".join(parts)
    if head in imports:
        resolved_head = imports[head]
        return ".".join([resolved_head, *parts[1:]])
    return ".".join(parts)


def _is_prompt_var_name(name: str) -> bool:
    low = name.lower()
    if low in ("system", "tools", "prompt", "messages", "prefix"):
        return True
    return any(h in low for h in _PROMPT_NAME_HINTS)


def _is_prompt_func_name(name: str) -> bool:
    low = name.lower()
    return any(h in low for h in _PROMPT_FUNC_HINTS)


def _has_sort_keys_true(call: ast.Call) -> bool:
    for kw in call.keywords:
        if kw.arg == "sort_keys" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
            return True
    return False


def _is_singleton_constant_choice(call: ast.Call) -> bool:
    """Avoid false positive on random.choice(['fixed']) where sequence has <= 1 constant element."""
    if len(call.args) == 1 and isinstance(call.args[0], (ast.List, ast.Tuple)):
        return len(call.args[0].elts) <= 1
    return False


def _is_literal_scalar_or_empty(expr: ast.AST) -> bool:
    return isinstance(expr, ast.Constant)


def _extract_target_names(target: ast.AST) -> list[str]:
    names: list[str] = []
    if isinstance(target, ast.Name):
        names.append(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            names.extend(_extract_target_names(elt))
    elif isinstance(target, ast.Starred):
        names.extend(_extract_target_names(target.value))
    return names


def _target_prompt_label(target: ast.AST) -> str | None:
    """Return a prompt identifier label if ``target`` writes into a prompt variable/attribute/dict key."""
    if isinstance(target, ast.Name):
        return target.id if _is_prompt_var_name(target.id) else None
    if isinstance(target, ast.Attribute):
        return target.attr if _is_prompt_var_name(target.attr) else None
    if isinstance(target, ast.Subscript):
        if (
            isinstance(target.slice, ast.Constant)
            and isinstance(target.slice.value, str)
            and (_is_prompt_var_name(target.slice.value) or target.slice.value == "content")
        ):
            return target.slice.value
        base = _target_prompt_label(target.value)
        if base is not None:
            return base
    return None


def _dict_has_cache_control(node: ast.Dict) -> bool:
    return any(isinstance(k, ast.Constant) and k.value == "cache_control" for k in node.keys)


def _is_final_uncached_user_message(node: ast.AST) -> bool:
    """Return True if ``node`` is a literal dict ``{"role": "user", ...}`` without ``cache_control``."""
    if not isinstance(node, ast.Dict):
        return False
    if _dict_has_cache_control(node):
        return False
    for k, v in zip(node.keys, node.values, strict=True):
        if (
            isinstance(k, ast.Constant)
            and k.value == "role"
            and isinstance(v, ast.Constant)
            and v.value == "user"
        ):
            return True
    return False


def _expr_taints(
    expr: ast.AST,
    env: dict[str, list[_TaintItem]],
    imports: dict[str, str],
    local_defs: set[str],
    shadowed: set[str] | None = None,
) -> list[_TaintItem]:
    """Recursively evaluate taints in an expression, honoring determinism wrappers and shadowing."""
    shad = shadowed or set()
    found: list[_TaintItem] = []

    def _visit(node: ast.AST, cur_shad: set[str], *, in_sorted_or_len: bool = False) -> None:
        # Constant dead-branch short-circuiting for ternary: `"fixed" if True else time.time()`
        if isinstance(node, ast.IfExp) and isinstance(node.test, ast.Constant):
            if bool(node.test.value):
                _visit(node.body, cur_shad, in_sorted_or_len=in_sorted_or_len)
            else:
                _visit(node.orelse, cur_shad, in_sorted_or_len=in_sorted_or_len)
            return

        # Membership test `x in {"a", "b"}` does not iterate set order into output
        if isinstance(node, ast.Compare):
            _visit(node.left, cur_shad, in_sorted_or_len=in_sorted_or_len)
            for op, comp in zip(node.ops, node.comparators, strict=True):
                if isinstance(op, (ast.In, ast.NotIn)) and isinstance(comp, (ast.Set, ast.SetComp)):
                    continue
                _visit(comp, cur_shad, in_sorted_or_len=in_sorted_or_len)
            return

        # Comprehension / generator lexical shadowing
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            if isinstance(node, ast.SetComp) and not in_sorted_or_len:
                found.append(
                    (
                        LintTier.BUSTS,
                        "unsorted_set_literal",
                        "Unsorted set comprehension order varies across PYTHONHASHSEED, busting prefix hashes.",
                        node,
                    )
                )
            inner_shad = set(cur_shad)
            for gen in node.generators:
                _visit(gen.iter, inner_shad, in_sorted_or_len=False)
                inner_shad.update(_extract_target_names(gen.target))
                for cond in gen.ifs:
                    _visit(cond, inner_shad, in_sorted_or_len=False)
            _visit(node.elt, inner_shad, in_sorted_or_len=False)
            return

        if isinstance(node, ast.DictComp):
            inner_shad = set(cur_shad)
            for gen in node.generators:
                _visit(gen.iter, inner_shad, in_sorted_or_len=False)
                inner_shad.update(_extract_target_names(gen.target))
                for cond in gen.ifs:
                    _visit(cond, inner_shad, in_sorted_or_len=False)
            _visit(node.key, inner_shad, in_sorted_or_len=False)
            _visit(node.value, inner_shad, in_sorted_or_len=False)
            return

        if isinstance(node, ast.Lambda):
            inner_shad = set(cur_shad)
            for arg in (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            ):
                inner_shad.add(arg.arg)
            if node.args.vararg:
                inner_shad.add(node.args.vararg.arg)
            if node.args.kwarg:
                inner_shad.add(node.args.kwarg.arg)
            _visit(node.body, inner_shad, in_sorted_or_len=False)
            return

        if isinstance(node, ast.Set):
            if not in_sorted_or_len and not all(
                isinstance(e, ast.Constant) and isinstance(e.value, int) for e in node.elts
            ):
                found.append(
                    (
                        LintTier.BUSTS,
                        "unsorted_set_literal",
                        "Unsorted set literal order varies across PYTHONHASHSEED, busting prefix hashes.",
                        node,
                    )
                )
            for elt in node.elts:
                _visit(elt, cur_shad, in_sorted_or_len=in_sorted_or_len)
            return

        if isinstance(node, ast.Subscript):
            # os.environ["KEY"]
            resolved_base = _resolve_dotted_name(node.value, imports, local_defs)
            if resolved_base == "os.environ":
                found.append(
                    (
                        LintTier.MAYBE,
                        "env_source:os.environ",
                        "os.environ[...] value may drift across replicas or deploys.",
                        node,
                    )
                )
                return
            _visit(node.value, cur_shad, in_sorted_or_len=False)
            _visit(node.slice, cur_shad, in_sorted_or_len=False)
            return

        if isinstance(node, ast.Call):
            resolved = _resolve_dotted_name(node.func, imports, local_defs)
            raw_parts = _raw_dotted_parts(node.func)
            last_attr = raw_parts[-1] if raw_parts else ""

            # Determinism-preserving wrappers: sorted(...) and len(...) neutralize inner set order!
            if resolved in ("sorted", "len") and resolved not in local_defs:
                for a in node.args:
                    _visit(a, cur_shad, in_sorted_or_len=True)
                for kw in node.keywords:
                    _visit(kw.value, cur_shad, in_sorted_or_len=False)
                return

            # 1. Resolved volatile calls (only real imported/qualified symbols, never user def uuid4())
            if resolved in _VOLATILE_CALLS:
                if resolved == "random.choice" and _is_singleton_constant_choice(node):
                    return
                label = _RULE_LABEL.get(resolved, resolved)
                found.append(
                    (LintTier.BUSTS, f"volatile_call:{label}", _VOLATILE_CALLS[resolved], node)
                )
                return

            # 2. json.dumps (ONLY json module, never pickle.dumps; skip scalar literals)
            if resolved == "json.dumps":
                if not _has_sort_keys_true(node) and not (
                    len(node.args) == 1 and _is_literal_scalar_or_empty(node.args[0])
                ):
                    found.append(
                        (
                            LintTier.MAYBE,
                            "unsorted_json_dumps",
                            "json.dumps() without sort_keys=True can silently reorder keys and bust prefix hashes.",
                            node,
                        )
                    )
                for a in node.args:
                    _visit(a, cur_shad, in_sorted_or_len=False)
                for kw in node.keywords:
                    _visit(kw.value, cur_shad, in_sorted_or_len=False)
                return

            # 3. Maybe env calls
            if resolved in _MAYBE_CALLS:
                found.append(
                    (LintTier.MAYBE, f"env_source:{resolved}", _MAYBE_CALLS[resolved], node)
                )
                return

            # 4. External loads (json.load, yaml.safe_load)
            if resolved in _EXTERNAL_LOAD_CALLS:
                found.append(
                    (
                        LintTier.UNKNOWN,
                        f"external_load:{resolved}",
                        _EXTERNAL_LOAD_CALLS[resolved],
                        node,
                    )
                )
                return

            # 5. Dynamic eval/exec
            if resolved in _UNKNOWN_CALLS and resolved not in local_defs:
                found.append(
                    (LintTier.UNKNOWN, f"dynamic_call:{resolved}", _UNKNOWN_CALLS[resolved], node)
                )
                return

            # 6. External file/template reads (.read_text, .read_bytes, .read, .readlines, .render)
            if isinstance(node.func, ast.Attribute) and last_attr in _EXTERNAL_READ_METHODS:
                found.append(
                    (
                        LintTier.UNKNOWN,
                        f"external_template_or_file:{resolved or last_attr}",
                        f"Prompt content loaded via {resolved or last_attr}() cannot be statically proven stable.",
                        node,
                    )
                )
                return

            # 7. Unsorted set(iterable) (skip empty set() constructor and sorted/len-wrapped sets)
            if resolved == "set" and resolved not in local_defs:
                if not in_sorted_or_len and len(node.args) > 0:
                    found.append(
                        (
                            LintTier.BUSTS,
                            "unsorted_set_iteration",
                            "Unsorted set() iteration order varies across PYTHONHASHSEED, busting prefix hashes.",
                            node,
                        )
                    )
                for a in node.args:
                    _visit(a, cur_shad, in_sorted_or_len=in_sorted_or_len)
                return

            # Recurse into call arguments & receiver
            _visit(node.func, cur_shad, in_sorted_or_len=False)
            for a in node.args:
                _visit(a, cur_shad, in_sorted_or_len=False)
            for kw in node.keywords:
                _visit(kw.value, cur_shad, in_sorted_or_len=False)
            return

        if isinstance(node, ast.Name):
            if node.id not in cur_shad and node.id in env:
                for tier, rid, msg, _orig in env[node.id]:
                    found.append((tier, rid, msg, node))
            return

        for child in ast.iter_child_nodes(node):
            _visit(child, cur_shad, in_sorted_or_len=False)

    _visit(expr, set(shad), in_sorted_or_len=False)
    return found


def _collect_api_calls(expr: ast.AST) -> list[ast.Call]:
    """Find all LLM API sink calls anywhere inside an expression (including Assign/Await/Return)."""
    calls: list[ast.Call] = []
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Call):
            dotted = ".".join(_raw_dotted_parts(sub.func))
            if any(dotted == s or dotted.endswith("." + s) for s in _API_SINK_SUFFIXES):
                calls.append(sub)
    return calls


def _merge_envs(
    a: dict[str, list[_TaintItem]], b: dict[str, list[_TaintItem]]
) -> dict[str, list[_TaintItem]]:
    merged: dict[str, list[_TaintItem]] = {k: list(v) for k, v in a.items()}
    for k, items in b.items():
        if k not in merged:
            merged[k] = list(items)
        else:
            existing_ids = {(t[0], t[1]) for t in merged[k]}
            for item in items:
                if (item[0], item[1]) not in existing_ids:
                    merged[k].append(item)
                    existing_ids.add((item[0], item[1]))
    return merged


def _lint_parsed_tree(tree: ast.Module, lines: list[str], *, file_path: str) -> list[LintFinding]:
    findings: list[LintFinding] = []
    seen_keys: set[tuple[int, int, str]] = set()

    def _emit(node: ast.AST, tier: LintTier, rule_id: str, summary: str, rec: str = "") -> None:
        ln = getattr(node, "lineno", 1)
        raw_col = getattr(node, "col_offset", 0)
        line_text = lines[ln - 1] if 1 <= ln <= len(lines) else ""
        char_col = _byte_col_to_char_col(line_text, raw_col)
        key = (ln, char_col, rule_id)
        if key in seen_keys:
            return
        seen_keys.add(key)
        default_rec = (
            "Move dynamic values to the final uncached user message or pass sort_keys=True."
            if tier != LintTier.UNKNOWN
            else "Audit the external template/file or pass a recorded trace to `cachetoll replay`."
        )
        findings.append(
            LintFinding(
                file_path=file_path,
                line=ln,
                col=char_col,
                tier=tier,
                rule_id=rule_id,
                summary=summary,
                source_snippet=line_text.strip()[:120],
                recommendation=rec or default_rec,
            )
        )

    def _inspect_api_call(
        call: ast.Call,
        env: dict[str, list[_TaintItem]],
        imports: dict[str, str],
        local_defs: set[str],
    ) -> None:
        # Collect keyword arguments including statically literal **{"system": ...}
        kw_pairs: list[tuple[str, ast.AST]] = []
        for kw in call.keywords:
            if kw.arg is not None:
                kw_pairs.append((kw.arg, kw.value))
            elif isinstance(kw.value, ast.Dict):
                for k_node, v_node in zip(kw.value.keys, kw.value.values, strict=True):
                    if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str):
                        kw_pairs.append((k_node.value, v_node))

        for arg_name, arg_expr in kw_pairs:
            if arg_name in ("system", "tools"):
                for tier, rid, msg, src_node in _expr_taints(arg_expr, env, imports, local_defs):
                    _emit(src_node, tier, rid, f"API call argument '{arg_name}': {msg}")
            elif arg_name == "messages":
                # Cached-prefix position awareness: a dynamic value ONLY in the final uncached
                # user message is the recommended cache-friendly layout -> do not flag!
                if isinstance(arg_expr, (ast.List, ast.Tuple)) and len(arg_expr.elts) > 0:
                    last_idx = len(arg_expr.elts) - 1
                    for idx, elt in enumerate(arg_expr.elts):
                        if idx == last_idx and _is_final_uncached_user_message(elt):
                            continue
                        for tier, rid, msg, src_node in _expr_taints(elt, env, imports, local_defs):
                            _emit(
                                src_node,
                                tier,
                                rid,
                                f"API call prefix message[{idx}]: {msg}",
                            )
                else:
                    for tier, rid, msg, src_node in _expr_taints(
                        arg_expr, env, imports, local_defs
                    ):
                        _emit(src_node, tier, rid, f"API call argument 'messages': {msg}")

    def _update_imports(stmt: ast.stmt, imports: dict[str, str], local_defs: set[str]) -> None:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                local_name = alias.asname or alias.name.split(".")[0]
                imports[local_name] = alias.name if alias.asname else alias.name.split(".")[0]
                local_defs.discard(local_name)
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            for alias in stmt.names:
                if alias.name == "*":
                    continue
                local_name = alias.asname or alias.name
                imports[local_name] = f"{stmt.module}.{alias.name}"
                local_defs.discard(local_name)

    def _walk_stmts(
        stmts: list[ast.stmt],
        env: dict[str, list[_TaintItem]],
        imports: dict[str, str],
        local_defs: set[str],
        *,
        in_prompt_func: bool,
    ) -> dict[str, list[_TaintItem]]:
        cur_env = {k: list(v) for k, v in env.items()}
        cur_imports = dict(imports)
        cur_defs = set(local_defs)

        for stmt in stmts:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                _update_imports(stmt, cur_imports, cur_defs)
                continue

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                cur_defs.add(stmt.name)
                fn_defs = set(cur_defs)
                fn_env = {k: list(v) for k, v in cur_env.items()}
                # Parameters shadow outer variables
                for arg in (
                    *stmt.args.posonlyargs,
                    *stmt.args.args,
                    *stmt.args.kwonlyargs,
                ):
                    fn_env.pop(arg.arg, None)
                    fn_defs.add(arg.arg)
                if stmt.args.vararg:
                    fn_env.pop(stmt.args.vararg.arg, None)
                    fn_defs.add(stmt.args.vararg.arg)
                if stmt.args.kwarg:
                    fn_env.pop(stmt.args.kwarg.arg, None)
                    fn_defs.add(stmt.args.kwarg.arg)
                child_prompt = in_prompt_func or _is_prompt_func_name(stmt.name)
                _walk_stmts(stmt.body, fn_env, cur_imports, fn_defs, in_prompt_func=child_prompt)
                continue

            if isinstance(stmt, ast.ClassDef):
                cur_defs.add(stmt.name)
                _walk_stmts(
                    stmt.body, cur_env, cur_imports, cur_defs, in_prompt_func=in_prompt_func
                )
                continue

            # Compound control-flow traversal (If, For, While, With, Try, Match)
            if isinstance(stmt, ast.If):
                for api_call in _collect_api_calls(stmt.test):
                    _inspect_api_call(api_call, cur_env, cur_imports, cur_defs)
                env_then = _walk_stmts(
                    stmt.body, cur_env, cur_imports, cur_defs, in_prompt_func=in_prompt_func
                )
                env_else = (
                    _walk_stmts(
                        stmt.orelse, cur_env, cur_imports, cur_defs, in_prompt_func=in_prompt_func
                    )
                    if stmt.orelse
                    else cur_env
                )
                cur_env = _merge_envs(env_then, env_else)
                continue

            if isinstance(stmt, (ast.For, ast.AsyncFor)):
                for api_call in _collect_api_calls(stmt.iter):
                    _inspect_api_call(api_call, cur_env, cur_imports, cur_defs)
                iter_taints = _expr_taints(stmt.iter, cur_env, cur_imports, cur_defs)
                loop_env = {k: list(v) for k, v in cur_env.items()}
                for nm in _extract_target_names(stmt.target):
                    if iter_taints:
                        loop_env[nm] = list(iter_taints)
                    else:
                        loop_env.pop(nm, None)
                body_env = _walk_stmts(
                    stmt.body, loop_env, cur_imports, cur_defs, in_prompt_func=in_prompt_func
                )
                else_env = (
                    _walk_stmts(
                        stmt.orelse, cur_env, cur_imports, cur_defs, in_prompt_func=in_prompt_func
                    )
                    if stmt.orelse
                    else cur_env
                )
                cur_env = _merge_envs(body_env, else_env)
                continue

            if isinstance(stmt, ast.While):
                for api_call in _collect_api_calls(stmt.test):
                    _inspect_api_call(api_call, cur_env, cur_imports, cur_defs)
                body_env = _walk_stmts(
                    stmt.body, cur_env, cur_imports, cur_defs, in_prompt_func=in_prompt_func
                )
                else_env = (
                    _walk_stmts(
                        stmt.orelse, cur_env, cur_imports, cur_defs, in_prompt_func=in_prompt_func
                    )
                    if stmt.orelse
                    else cur_env
                )
                cur_env = _merge_envs(body_env, else_env)
                continue

            if isinstance(stmt, (ast.With, ast.AsyncWith)):
                with_env = {k: list(v) for k, v in cur_env.items()}
                for item in stmt.items:
                    for api_call in _collect_api_calls(item.context_expr):
                        _inspect_api_call(api_call, with_env, cur_imports, cur_defs)
                    if item.optional_vars is not None:
                        taints = _expr_taints(item.context_expr, with_env, cur_imports, cur_defs)
                        for nm in _extract_target_names(item.optional_vars):
                            if taints:
                                with_env[nm] = list(taints)
                            else:
                                with_env.pop(nm, None)
                cur_env = _walk_stmts(
                    stmt.body, with_env, cur_imports, cur_defs, in_prompt_func=in_prompt_func
                )
                continue

            if isinstance(stmt, ast.Try) or (
                hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)
            ):
                body_env = _walk_stmts(
                    stmt.body, cur_env, cur_imports, cur_defs, in_prompt_func=in_prompt_func
                )
                merged = body_env
                for handler in stmt.handlers:
                    h_env = _walk_stmts(
                        handler.body, cur_env, cur_imports, cur_defs, in_prompt_func=in_prompt_func
                    )
                    merged = _merge_envs(merged, h_env)
                if stmt.orelse:
                    merged = _walk_stmts(
                        stmt.orelse, merged, cur_imports, cur_defs, in_prompt_func=in_prompt_func
                    )
                if stmt.finalbody:
                    merged = _walk_stmts(
                        stmt.finalbody, merged, cur_imports, cur_defs, in_prompt_func=in_prompt_func
                    )
                cur_env = merged
                continue

            if isinstance(stmt, ast.Match):
                for api_call in _collect_api_calls(stmt.subject):
                    _inspect_api_call(api_call, cur_env, cur_imports, cur_defs)
                merged_match = cur_env
                for case in stmt.cases:
                    c_env = _walk_stmts(
                        case.body, cur_env, cur_imports, cur_defs, in_prompt_func=in_prompt_func
                    )
                    merged_match = _merge_envs(merged_match, c_env)
                cur_env = merged_match
                continue

            # Assignments (Assign, AnnAssign, AugAssign)
            if isinstance(stmt, ast.Assign):
                for api_call in _collect_api_calls(stmt.value):
                    _inspect_api_call(api_call, cur_env, cur_imports, cur_defs)
                taints = _expr_taints(stmt.value, cur_env, cur_imports, cur_defs)
                for target in stmt.targets:
                    prompt_label = _target_prompt_label(target)
                    for nm in _extract_target_names(target):
                        if taints:
                            cur_env[nm] = list(taints)
                        else:
                            # Clean reassignment kills stale taint!
                            cur_env.pop(nm, None)
                    if prompt_label is not None and taints:
                        for tier, rid, msg, src_node in taints:
                            _emit(src_node, tier, rid, f"Prompt target '{prompt_label}': {msg}")
                continue

            if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                for api_call in _collect_api_calls(stmt.value):
                    _inspect_api_call(api_call, cur_env, cur_imports, cur_defs)
                taints = _expr_taints(stmt.value, cur_env, cur_imports, cur_defs)
                prompt_label = _target_prompt_label(stmt.target)
                for nm in _extract_target_names(stmt.target):
                    if taints:
                        cur_env[nm] = list(taints)
                    else:
                        cur_env.pop(nm, None)
                if prompt_label is not None and taints:
                    for tier, rid, msg, src_node in taints:
                        _emit(src_node, tier, rid, f"Prompt target '{prompt_label}': {msg}")
                continue

            if isinstance(stmt, ast.AugAssign):
                for api_call in _collect_api_calls(stmt.value):
                    _inspect_api_call(api_call, cur_env, cur_imports, cur_defs)
                taints = _expr_taints(stmt.value, cur_env, cur_imports, cur_defs)
                prompt_label = _target_prompt_label(stmt.target)
                if taints:
                    for nm in _extract_target_names(stmt.target):
                        cur_env[nm] = _merge_envs({nm: cur_env.get(nm, [])}, {nm: taints})[nm]
                    if prompt_label is not None:
                        for tier, rid, msg, src_node in taints:
                            _emit(src_node, tier, rid, f"Prompt target '{prompt_label}': {msg}")
                continue

            if isinstance(stmt, ast.Return) and stmt.value is not None:
                api_calls = _collect_api_calls(stmt.value)
                for api_call in api_calls:
                    _inspect_api_call(api_call, cur_env, cur_imports, cur_defs)
                if in_prompt_func and not api_calls:
                    for tier, rid, msg, src_node in _expr_taints(
                        stmt.value, cur_env, cur_imports, cur_defs
                    ):
                        _emit(src_node, tier, rid, f"Prompt builder return value: {msg}")
                continue

            if isinstance(stmt, ast.Expr):
                for api_call in _collect_api_calls(stmt.value):
                    _inspect_api_call(api_call, cur_env, cur_imports, cur_defs)
                # Container mutation sinks: messages.append(...), prompt_parts.extend(...)
                if (
                    isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Attribute)
                    and stmt.value.func.attr in ("append", "extend", "insert")
                ):
                    recv_label = _target_prompt_label(stmt.value.func.value)
                    if recv_label is not None:
                        for call_arg in stmt.value.args:
                            for tier, rid, msg, src_node in _expr_taints(
                                call_arg, cur_env, cur_imports, cur_defs
                            ):
                                _emit(
                                    src_node,
                                    tier,
                                    rid,
                                    f"Prompt container '{recv_label}.{stmt.value.func.attr}()': {msg}",
                                )

        return cur_env

    _walk_stmts(tree.body, env={}, imports={}, local_defs=set(), in_prompt_func=False)
    return findings


def _decode_python_bytes(raw_bytes: bytes) -> str:
    """Decode Python source bytes honoring UTF-8 BOM and PEP 263 coding cookies."""
    encoding, _ = tokenize.detect_encoding(BytesIO(raw_bytes).readline)
    text = raw_bytes.decode(encoding, errors="replace")
    if text.startswith("\ufeff"):
        text = text[1:]
    return text


def lint_source_bytes(raw_bytes: bytes, *, file_path: str = "<bytes>") -> list[LintFinding]:
    """Statically lint Python source bytes using ``ast.parse`` only (BOM & PEP 263 safe)."""
    try:
        tree = ast.parse(raw_bytes, filename=file_path)
    except SyntaxError as exc:
        offset = exc.offset or 1
        return [
            LintFinding(
                file_path=file_path,
                line=exc.lineno or 1,
                col=max(0, offset - 1),
                tier=LintTier.UNKNOWN,
                rule_id="syntax_error",
                summary=f"Could not parse Python file: {exc.msg}",
            )
        ]
    except (ValueError, RecursionError) as exc:
        return [
            LintFinding(
                file_path=file_path,
                line=1,
                col=0,
                tier=LintTier.UNKNOWN,
                rule_id="parse_error",
                summary=f"Could not parse Python file: {exc}",
            )
        ]

    text = _decode_python_bytes(raw_bytes)
    lines = text.split("\n")
    return _lint_parsed_tree(tree, lines, file_path=file_path)


def lint_source(source: str, *, file_path: str = "<string>") -> list[LintFinding]:
    """Statically lint Python source text using ``ast.parse`` only (zero code execution)."""
    return lint_source_bytes(source.encode("utf-8"), file_path=file_path)


def lint_path(target: Path) -> LintReport:
    """Recursively lint a Python file or directory without executing any target code."""
    if not target.exists():
        raise FileNotFoundError(f"Lint target path does not exist: {target}")
    t0 = time.perf_counter()
    if target.is_file():
        files = [target]
    else:
        files = sorted(
            p
            for p in target.rglob("*.py")
            if not any(part in _IGNORED_DIRS for part in p.relative_to(target).parts)
        )

    all_findings: list[LintFinding] = []
    scanned = 0
    for p in files:
        try:
            raw = p.read_bytes()
        except OSError as exc:
            all_findings.append(
                LintFinding(
                    file_path=str(p),
                    line=1,
                    col=0,
                    tier=LintTier.UNKNOWN,
                    rule_id="unreadable_file",
                    summary=f"Could not read Python file: {exc}",
                )
            )
            continue
        scanned += 1
        all_findings.extend(lint_source_bytes(raw, file_path=str(p)))

    busts = sum(1 for f in all_findings if f.tier == LintTier.BUSTS)
    maybe = sum(1 for f in all_findings if f.tier == LintTier.MAYBE)
    unknown = sum(1 for f in all_findings if f.tier == LintTier.UNKNOWN)
    return LintReport(
        files_scanned=scanned,
        busts_count=busts,
        maybe_count=maybe,
        unknown_count=unknown,
        findings=all_findings,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def format_sarif_uri(file_path: str) -> str:
    """Percent-encode a filesystem path into a valid relative/file SARIF artifactLocation URI."""
    return quote(file_path.replace("\\", "/"), safe="/:@-._~")
