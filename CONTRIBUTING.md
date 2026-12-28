# Contributing

To propose a change, fork this repository, create a branch in your fork, and
open a pull request against `main`. Repository access remains with the owner;
opening a pull request does not give permission to push or merge changes.

Describe the mathematical claim or documentation issue being addressed. For
proof changes, include the relevant assumptions and update examples or the
axiom audit when adding public declarations.

Before submitting, run the checks in the [README](README.md#build-and-use):

```sh
lake build
lake env lean Quickstart.lean
lake env lean Audit.lean
```

CI also validates the audit output with `scripts/check_axioms.py`. The owner
reviews proposed changes and decides which to merge. Workflows from outside
contributors may wait for approval before running.
