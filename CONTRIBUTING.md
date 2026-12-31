# Contributing to PIXL

Thank you for helping. Bug reports, fixes, tests and documentation are all welcome.

- **Before a large change, open an issue.** PIXL makes no decisions for its
  caller, and a feature that guesses will be declined however well it is written.
- **Read first:** [CLAUDE.md](CLAUDE.md) (the index and the contracts), the
  topic doc for the code you touch, and the [pitfalls](docs/engine/pitfalls.md) it names.
- **Build and test:** [building.md](docs/engine/building.md). `cargo fmt`,
  `cargo clippy` with no warnings, and a test whose expected value comes from a
  formula, a specification or a reference file, never from PIXL's own output.
- **Colour and other formulas are proved in Lean** ([`proofs/pixlrgb/`](proofs/pixlrgb/README.md)).
  Don't change a proved formula without changing its proof, and prove a new one
  the same way: no `sorry`, no `native_decide`. If the proof and the code
  disagree, the code is wrong until shown otherwise.
- **Test files** must be your own, public domain or openly licensed. State where
  each came from. Remove locations, serial numbers and names from photos.
- **Code from elsewhere** must be under a permissive licence, with its notice
  added to [`licences/`](licences/). GPL, AGPL and LGPL code can't be accepted.

## Licence

PIXL is under the [Mozilla Public License 2.0](LICENSE). What you contribute is
licensed under the same terms; you keep your copyright. Sign off each commit
(`git commit -s`) to certify the [Developer Certificate of Origin](https://developercertificate.org/).
