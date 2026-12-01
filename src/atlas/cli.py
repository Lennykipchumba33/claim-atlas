"""The command line, so every published number can be regenerated in one command.

    python -m atlas.cli report              # the analysis, to stdout
    python -m atlas.cli report --write      # ... and results/ATLAS.md
    python -m atlas.cli vocabulary          # every family and pattern
    python -m atlas.cli classify [--unclassified] [--family KEY]
    python -m atlas.cli json                # machine-readable summary

Exit codes: 0 fine, 1 the published report is out of date with the data
(`--check`), 3 a usage error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analysis import SEED, build, markdown
from .corpus import classify, load_companies, load_vocabulary

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "results" / "ATLAS.md"


def _report(args) -> int:
    atlas = build(seed=args.seed)
    text = markdown(atlas)
    if args.check:
        current = REPORT.read_text(encoding="utf-8") if REPORT.exists() else ""
        # The report path may be monkeypatched in tests, so it is never assumed to
        # be inside the repository when it is printed.
        if current != text:
            print(f"{REPORT.name} is out of date; run `python -m atlas.cli report --write`")
            return 1
        print(f"{REPORT.name} matches a fresh run")
        return 0
    if args.write:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(text, encoding="utf-8")
        print(f"written to {REPORT}")
        return 0
    print(text)
    return 0


def _vocabulary(args) -> int:
    for family in load_vocabulary():
        print(f"{family.key:<16} {family.label}")
        print(f"  {family.note}")
        for pattern in family.patterns:
            print(f"    {pattern.pattern}")
    return 0


def _classify(args) -> int:
    classified = classify(load_companies(), load_vocabulary())
    for item in classified:
        if args.unclassified and item.families:
            continue
        if args.family and args.family not in item.families:
            continue
        families = ", ".join(item.families) or "—"
        print(f"{item.company.row:>4} {item.company.name:<28} {item.company.batch}  {families}")
    return 0


def _json(args) -> int:
    atlas = build(seed=args.seed)
    print(json.dumps({
        "total": atlas.total,
        "unclassified": atlas.unclassified,
        "mean_claims": round(atlas.mean_claims, 3),
        "claim_gini": round(atlas.claim_gini, 3),
        "families": [
            {"key": f.key, "n": f.n, "share": round(f.share, 4),
             "ci": [round(f.low, 4), round(f.high, 4)]}
            for f in atlas.families
        ],
        "batches": [
            {"key": b.key, "s26": round(b.s26, 4), "w26": round(b.w26, 4),
             "p": round(b.p_value, 4), "significant": b.significant}
            for b in atlas.batches
        ],
    }, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="atlas", description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=SEED)
    sub = parser.add_subparsers(dest="command", required=True)

    report = sub.add_parser("report", help="the analysis")
    report.add_argument("--write", action="store_true", help="write results/ATLAS.md")
    report.add_argument("--check", action="store_true", help="fail if ATLAS.md is stale")
    report.set_defaults(func=_report)

    vocab = sub.add_parser("vocabulary", help="every claim family and pattern")
    vocab.set_defaults(func=_vocabulary)

    cls = sub.add_parser("classify", help="per-company claims")
    cls.add_argument("--unclassified", action="store_true")
    cls.add_argument("--family", default=None)
    cls.set_defaults(func=_classify)

    js = sub.add_parser("json", help="machine-readable summary")
    js.set_defaults(func=_json)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
