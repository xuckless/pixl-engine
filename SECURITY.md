# Security

PIXL reads untrusted files, so a parser bug can be a security bug. Please report
one privately: on this repository, **Security → Report a vulnerability**. Don't
open a public issue for it.

Include the file or request that triggers it, the version or commit, and what
happens (a crash, a read out of bounds, unbounded memory or time).

Fixes go to the latest release. Every parser has a fuzz target in [`fuzz/`](fuzz/README.md);
a report that comes with a seed for one is the fastest to fix.
