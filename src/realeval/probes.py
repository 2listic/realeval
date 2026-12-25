"""Build a trust suite from capability suites: the original subsets plus one probe subset per trap type.

    realeval probe my-suite --out my-suite-trust

Source suites must share a grader, its options and a system prompt. Their subsets are copied unchanged (probe=capability,
same independence tag); each probe subset holds the items the domain's builder derived from every source item.
A probe subset inherits the weakest independence tag among its sources. The result is a normal frozen suite.
"""

import json
import shutil
from pathlib import Path

from . import domains
from .suite import MANIFEST, Independence, load_suite, rehash

WEAKEST = [Independence.in_distribution, Independence.heldout_instances, Independence.independent]


def build(sources: list[Path], out: Path, probes: list[str] | None = None, name: str | None = None) -> dict[str, int]:
    suites = [load_suite(p) for p in sources]
    if (len({s.grader for s in suites}) != 1 or len({s.prompt_sha256 for s in suites}) != 1
            or any(s.grader_options != suites[0].grader_options for s in suites)):
        raise ValueError("source suites must share one grader, its options and one system prompt")
    options = suites[0].grader_options
    domain = domains.get(suites[0].grader)
    probes = probes or list(domain.BUILDERS)
    unknown = [p for p in probes if p not in domain.BUILDERS]
    if unknown:
        raise ValueError(f"grader {suites[0].grader} has no probe {unknown[0]!r}; it has: {', '.join(domain.BUILDERS)}")
    out = Path(out)
    if (out / MANIFEST).exists():
        raise FileExistsError(f"{out} already holds a suite; pick a new folder")
    (out / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy(suites[0].root / suites[0].prompt, out / "system.txt")

    subsets, items, keys = [], [], set()
    for s in suites:
        for x in s.subsets:
            key = x.key if x.key not in keys else f"{s.name}-{x.key}"
            keys.add(key)
            shutil.copy(s.root / x.file, out / "data" / f"{key}.jsonl")
            subsets.append({"key": key, "label": x.label, "file": f"data/{key}.jsonl", "n": 0, "sha256": "",
                            "independence": x.independence.value, "probe": "capability",
                            "note": f"From {s.name}/{x.key}. {x.note}".strip()})
            items += [(it, x.independence) for it in s.items(x.key)]

    counts = {}
    for probe in probes:
        made = [(domain.BUILDERS[probe](it, options), ind) for it, ind in items]
        made = [(m, ind) for m, ind in made if m]
        counts[probe] = len(made)
        if not made:
            continue
        with (out / "data" / f"{probe}.jsonl").open("w", encoding="utf-8") as f:
            for m, _ in made:
                m = {k: v for k, v in m.items() if k != "subset"}
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        weakest = min((ind for _, ind in made), key=WEAKEST.index)
        subsets.append({"key": probe, "label": domain.LABELS.get(probe, probe), "file": f"data/{probe}.jsonl", "n": 0,
                        "sha256": "", "independence": weakest.value, "probe": probe, "note": domain.NOTES.get(probe, "")})

    manifest = {"name": name or out.name, "version": 1, "grader": suites[0].grader,
                **({"grader_options": options} if options else {}), "prompt": "system.txt",
                "prompt_sha256": "", "decoding": suites[0].decoding.model_dump(), "subsets": subsets}
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    rehash(out)
    load_suite(out)
    return counts
