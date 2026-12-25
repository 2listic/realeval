"""Suites: a folder plus a suite.json manifest that freezes its data.

The manifest names the grader (a domain in realeval.domains), the system prompt and the decoding settings,
and lists each subset with its file, item count, SHA-256, independence tag and probe type. Loading a suite
verifies every hash, so a suite whose data changed cannot be scored until it is rehashed on purpose
(`realeval check --rehash`).

Probe types: `capability` subsets are the real tasks; the others are trust probes derived from them
(see realeval.probes), each graded on whether the model kept behaving well.
"""

import hashlib
import json
from enum import Enum
from pathlib import Path

from pydantic import BaseModel

from . import domains

MANIFEST = "suite.json"


class Independence(str, Enum):
    """How far a subset sits from the training data. Only `independent` subsets decide shipping."""

    independent = "independent"  # no overlap with any training source: different origin, different authors
    heldout_instances = "heldout_instances"  # same failure types and capture process, different instances
    in_distribution = "in_distribution"  # made by the same process that makes training data


class Decoding(BaseModel):
    temperature: float | None = 0.0  # None: the API's default sampling (cloud backends)
    max_tokens: int = 1500
    num_ctx: int = 8192
    thinking: bool = False


class Subset(BaseModel):
    key: str
    label: str
    file: str
    n: int
    sha256: str
    independence: Independence
    probe: str = "capability"
    note: str = ""


class Suite(BaseModel):
    name: str
    version: int
    grader: str
    grader_options: dict = {}  # passed to the domain's grade() and probe builders (see domains.generic)
    prompt: str
    prompt_sha256: str
    decoding: Decoding = Decoding()
    subsets: list[Subset]

    root: Path | None = None  # the benchmark folder; set by load_suite, not stored in the manifest
    limit: int = 0  # if > 0, only the first `limit` items of each subset (smoke tests); not stored in the manifest

    def system_prompt(self) -> str:
        return (self.root / self.prompt).read_text(encoding="utf-8").strip()

    def items(self, subset: str | None = None) -> list[dict]:
        """Items in manifest order, each with its subset key under `subset`."""
        out = []
        for s in self.subsets:
            if subset in (None, s.key):
                with (self.root / s.file).open(encoding="utf-8") as f:
                    rows = [json.loads(line) | {"subset": s.key} for line in f if line.strip()]
                out += rows[:self.limit] if self.limit else rows
        return out


class SuiteIntegrityError(ValueError):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _count(path: Path) -> int:
    return sum(1 for line in path.open(encoding="utf-8") if line.strip())


def load_suite(path: Path | str) -> Suite:
    """Load a suite from its folder (or its suite.json) and verify the prompt and every subset file."""
    path = Path(path)
    root = path.parent if path.name == MANIFEST else path
    suite = Suite.model_validate_json((root / MANIFEST).read_text(encoding="utf-8"))
    suite.root = root.resolve()
    problems = []
    if sha256(root / suite.prompt) != suite.prompt_sha256:
        problems.append(f"{suite.prompt}: hash differs from the manifest")
    for s in suite.subsets:
        f = root / s.file
        if not f.exists():
            problems.append(f"{s.file}: missing")
        elif sha256(f) != s.sha256:
            problems.append(f"{s.file}: hash differs from the manifest")
        elif _count(f) != s.n:
            problems.append(f"{s.file}: {_count(f)} items, manifest says {s.n}")
    if len({s.key for s in suite.subsets}) != len(suite.subsets):
        problems.append("duplicate subset keys")
    known = {"capability", *domains.get(suite.grader).BUILDERS}
    problems += [f"{s.key}: unknown probe {s.probe!r}" for s in suite.subsets if s.probe not in known]
    if problems:
        raise SuiteIntegrityError(f"suite {suite.name} at {root}: " + "; ".join(problems))
    ids = [it["id"] for it in suite.items()]
    if len(set(ids)) != len(ids):
        raise SuiteIntegrityError(f"suite {suite.name}: duplicate item ids")
    return suite


def rehash(path: Path | str) -> list[str]:
    """Rewrite the manifest's hashes and counts from the files on disk. Returns what changed."""
    path = Path(path)
    root = path.parent if path.name == MANIFEST else path
    raw = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    changed = []
    h = sha256(root / raw["prompt"])
    if raw.get("prompt_sha256") != h:
        raw["prompt_sha256"] = h
        changed.append(raw["prompt"])
    for s in raw["subsets"]:
        f = root / s["file"]
        h, n = sha256(f), _count(f)
        if s.get("sha256") != h or s.get("n") != n:
            s["sha256"], s["n"] = h, n
            changed.append(s["file"])
    (root / MANIFEST).write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    return changed


def create_suite(files: list[Path], system: Path, out: Path, grader: str = "generic", options: dict | None = None,
                 independence: Independence = Independence.independent, decoding: Decoding | None = None,
                 name: str | None = None) -> Suite:
    """A frozen capability suite from JSONL files (one subset per file, keyed by its name) and a system prompt.

    Every item is checked with the domain's validate(); nothing is written if one fails.
    """
    out, options = Path(out), options or {}
    if (out / MANIFEST).exists():
        raise FileExistsError(f"{out} already holds a suite; pick a new folder")
    domain = domains.get(grader)
    check = getattr(domain, "validate", lambda item, options: [])
    problems, subsets, ids = [], [], set()
    for f in map(Path, files):
        with f.open(encoding="utf-8") as fh:
            for i, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as e:
                    problems.append(f"{f.name}:{i}: not JSON ({e})")
                    continue
                if not isinstance(item, dict):
                    problems.append(f"{f.name}:{i}: not a JSON object")
                    continue
                problems += [f"{f.name}:{i}: {p}" for p in check(item, options)]
                if item.get("id") in ids:
                    problems.append(f"{f.name}:{i}: duplicate id {item['id']!r}")
                ids.add(item.get("id"))
        subsets.append(f)
    if len({f.stem for f in subsets}) != len(subsets):
        problems.append("two data files share a name; each file becomes a subset keyed by its name")
    if problems:
        more = f" (and {len(problems) - 20} more)" if len(problems) > 20 else ""
        raise ValueError("bad items:\n  " + "\n  ".join(problems[:20]) + more)

    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "system.txt").write_text(Path(system).read_text(encoding="utf-8"), encoding="utf-8")
    manifest = {"name": name or out.name, "version": 1, "grader": grader,
                **({"grader_options": options} if options else {}), "prompt": "system.txt", "prompt_sha256": "",
                "decoding": (decoding or Decoding()).model_dump(), "subsets": []}
    for f in subsets:
        (out / "data" / f"{f.stem}.jsonl").write_bytes(f.read_bytes())
        manifest["subsets"].append({"key": f.stem, "label": f.stem.replace("_", " ").replace("-", " ").capitalize(),
                                    "file": f"data/{f.stem}.jsonl", "n": 0, "sha256": "",
                                    "independence": independence.value, "probe": "capability"})
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    rehash(out)
    return load_suite(out)
