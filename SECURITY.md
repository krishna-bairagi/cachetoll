# Security Policy

## Reporting a Vulnerability

Please open a private GitHub Security Advisory on `krishna-bairagi/cachetoll` with a minimal reproduction.

## Security Invariants

- **Zero execution of untrusted code:** `cachetoll lint` parses target Python files solely via `ast.parse` on raw bytes and never executes or imports scanned files.
- **No silent file clobbering:** CLI commands resolve all input and output paths before writing and refuse to overwrite inputs or colliding outputs, using atomic file replacement.
- **Strict HTML escaping & zero external CDNs:** HTML reports escape all untrusted fields with `html.escape` and make zero network requests.
