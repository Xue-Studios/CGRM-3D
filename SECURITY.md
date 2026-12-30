# Security Policy

## Threat Model & Deterministic Sandbox

`CGRM-3D` is designed to compile untrusted LLM-generated 3D CSG JSON scenes safely:

- **Zero `eval()` / Zero shell or GPU driver execution:** All geometry is evaluated through bounded pure-Rust `float64` SDF primitives with no filesystem, network, OpenGL, or subprocess access.
- **Resource bounds:** CSG tree nesting depth (`<= 24`), polar array count (`<= 64`), voxel mesh resolution (`20..144`), and scale factors are strictly clamped before voxel grid allocation to prevent memory exhaustion (DoS).

## Reporting Security Vulnerabilities

Xue Studios LLC takes the security of its software projects very seriously. If you discover a security vulnerability (such as an out-of-bounds panic, excessive memory allocation DoS, or malformed binary export issue), **please do not open a public GitHub issue**.

### How to Report

Send a confidential report directly to:

- **Email:** [security@xuestudios.com](mailto:security@xuestudios.com)
- **Subject:** `[SECURITY DISCLOSURE] - CGRM-3D - <Brief Description>`

Please include:
1. A clear description of the vulnerability and potential impact.
2. Minimal reproduction JSON input or CLI invocation (PoC).
3. The commit hash or release version tested.

### Response Timeline

- **Acknowledgment:** Within 48 hours of receipt.
- **Initial Assessment:** Within 5 business days.
- **Remediation:** Coordinated fix and release prior to public disclosure.
