"""One-line company pitches into a vocabulary, with every decision visible.

The corpus is 424 startup taglines. Turning those into numbers requires turning
prose into categories, and that step is where most "market analysis" quietly
becomes the author's opinion. So the classification here is deliberately
mechanical and auditable:

  * a fixed vocabulary of **claim families**, each a list of regex patterns
  * a company's families are every family whose pattern matches its tagline
  * a tagline that matches nothing is counted as **unclassified**, and that
    count is reported rather than hidden by a catch-all bucket

The alternative — a hand-written sector for each of 424 rows — is not
reproducible by a reader, and a reader who cannot reproduce the number has to
take it on trust. A regex is worse at nuance and better at being checked.

The one place judgement enters is the vocabulary itself, which is why it is a
data file (`data/claim_vocabulary.json`) with a comment per family, and why
`python -m atlas.cli vocabulary` prints every pattern.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = ROOT / "data" / "companies.csv"
DEFAULT_VOCAB = ROOT / "data" / "claim_vocabulary.json"


@dataclass(frozen=True)
class Company:
    row: int
    name: str
    pitch: str
    sector: str
    batch: str

    @property
    def text(self) -> str:
        """What the classifier reads: the pitch. Never the sector, which is given."""
        return self.pitch


@dataclass(frozen=True)
class Family:
    key: str
    label: str
    note: str
    patterns: tuple[re.Pattern[str], ...]

    def matches(self, text: str) -> bool:
        return any(p.search(text) for p in self.patterns)


@dataclass
class Classification:
    company: Company
    families: list[str] = field(default_factory=list)

    @property
    def classified(self) -> bool:
        return bool(self.families)


def load_companies(path: Path = DEFAULT_CSV) -> list[Company]:
    """Read the CSV, failing loudly on a row that cannot be used.

    A silent skip is how a corpus of 424 becomes a corpus of 380 in someone
    else's rerun. Every rejection names the row.
    """
    out: list[Company] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"#", "Company", "What it does", "Sector", "Batch"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        for raw in reader:
            name = (raw.get("Company") or "").strip()
            pitch = (raw.get("What it does") or "").strip()
            if not name or not pitch:
                raise ValueError(f"row {raw.get('#')} has no company name or no pitch")
            out.append(
                Company(
                    row=int(raw["#"]),
                    name=name,
                    pitch=pitch,
                    sector=(raw.get("Sector") or "").strip(),
                    batch=(raw.get("Batch") or "").strip(),
                )
            )
    if not out:
        raise ValueError(f"{path} has no companies")
    return out


def load_vocabulary(path: Path = DEFAULT_VOCAB) -> list[Family]:
    data = json.loads(path.read_text(encoding="utf-8"))
    families: list[Family] = []
    seen: set[str] = set()
    for item in data["families"]:
        key = item["key"]
        if key in seen:
            raise ValueError(f"duplicate family key: {key}")
        seen.add(key)
        if not item.get("patterns"):
            raise ValueError(f"family {key} has no patterns")
        try:
            patterns = tuple(re.compile(p, re.IGNORECASE) for p in item["patterns"])
        except re.error as exc:
            raise ValueError(f"family {key} has an invalid pattern: {exc}") from exc
        families.append(Family(key, item.get("label", key), item.get("note", ""), patterns))
    if not families:
        raise ValueError("vocabulary is empty")
    return families


def classify(companies: list[Company], families: list[Family]) -> list[Classification]:
    return [
        Classification(c, [f.key for f in families if f.matches(c.text)])
        for c in companies
    ]


def counts(classified: list[Classification], families: list[Family]) -> dict[str, int]:
    """How many companies claim each family. Multi-label: the sum exceeds the corpus."""
    out = {f.key: 0 for f in families}
    for item in classified:
        for key in item.families:
            out[key] += 1
    return out


def co_occurrence(
    classified: list[Classification], families: list[Family]
) -> list[tuple[str, str, int]]:
    """Every pair of families that appears on the same tagline, with its count."""
    pairs: dict[tuple[str, str], int] = {}
    for item in classified:
        keys = sorted(item.families)
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                pairs[(a, b)] = pairs.get((a, b), 0) + 1
    return sorted(
        ((a, b, n) for (a, b), n in pairs.items()), key=lambda row: (-row[2], row[0], row[1])
    )


def sector_shares(classified: list[Classification]) -> dict[str, dict[str, float]]:
    """Claim share by the given sector column, for each family.

    The sector is the organiser's own label, not this repository's. Comparing
    claim density across it answers "is 'AI-native' a general rhetorical move or
    the habit of one sector", which a global count cannot.
    """
    sectors: dict[str, dict[str, float]] = {}
    for item in classified:
        bucket = sectors.setdefault(item.company.sector, {"n": 0, "claims": 0})
        bucket["n"] += 1
        bucket["claims"] += len(item.families)
    return sectors
