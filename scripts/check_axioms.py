"""Validate the output of `lake env lean Audit.lean` against standard axioms."""

import argparse
from pathlib import Path
import re


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="UTF-8 output from Audit.lean")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent
    source = (repo / "Audit.lean").read_text(encoding="utf-8")
    expected = set(re.findall(r"^#print axioms\s+(\S+)\s*$", source, re.MULTILINE))
    output = args.log.read_text(encoding="utf-8-sig")
    records = re.findall(
        r"'([^']+)' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)",
        output,
    )
    if not expected:
        raise SystemExit("Audit.lean does not list any declarations to check.")

    allowed = {"propext", "Classical.choice", "Quot.sound"}
    seen = set()
    errors = []
    for name, names in records:
        seen.add(name)
        actual = {value.strip() for value in names.split(",") if value.strip()}
        unexpected = actual - allowed
        if unexpected:
            errors.append(f"{name}: unexpected axioms: {', '.join(sorted(unexpected))}")

    missing = expected - seen
    if missing:
        errors.append("Missing audit results: " + ", ".join(sorted(missing)))
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"All {len(expected)} audited declarations use only standard Lean axioms.")


if __name__ == "__main__":
    main()
