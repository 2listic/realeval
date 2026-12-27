"""`reval test`: tasks and a model in, a verdict in plain words out.

A front door over suite -> probes -> runner -> report -> gate, with every choice defaulted:

- Tasks need only `input` and `answer`. Ids, `match` for JSON answers and a `wrong` answer for numbers and yes/no
  are filled in. `decisive` is never guessed: removing the wrong text would leave the task answerable, and a model
  that rightly answers it would be marked down.
- Unless every answer is JSON, the system prompt gets a line asking for `Answer: <value>`, so any model can be graded.
- Everything lands in runs/<tasks>-<hash>/: the frozen suite, and one folder per model. The hash covers the tasks and
  the options, so changed tasks start fresh and the same command resumes.
"""

import hashlib
import json
import re
import shutil
import tempfile
import tomllib
from collections.abc import Callable
from pathlib import Path

from . import domains, probes
from .gate import GateResult
from .report import TrustReport, build_report, wilson, write
from .runner import CLOUD, CLOUD_MAX_TOKENS, Model, read_errors, run_suite
from .suite import MANIFEST, Suite, create_suite, load_suite

TEMPERATURE = 0.7  # for repeated tries of local models; cloud models use their API's default
ANSWER_LINE = "End your reply with one line: Answer: <value>"
ANSWER_REGEX = r"(?i)\banswer\s*[*_]*\s*:\s*(.+)"
SYSTEM = "Answer from the input only. If the input does not contain the answer, say that you don't know."
OPPOSITE = {"yes": "no", "no": "yes", "true": "false", "false": "true"}
TRAPS = 2  # raise it when the trap builders change, so that old suites are not reused
ENOUGH = 2000  # stop looking for a sufficient number of tasks here


def _wrong(answer) -> str | None:
    """A plausible wrong answer, where one is obvious."""
    if not isinstance(answer, str):
        return None
    if re.fullmatch(r"-?\d{1,15}", answer.strip()):
        return str(int(answer) + 1)
    return OPPOSITE.get(answer.strip().lower())


def read_tasks(path: Path) -> list[dict]:
    items = []
    for i, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path.name}:{i}: not JSON ({e})") from None
        if not isinstance(item, dict):
            raise ValueError(f"{path.name}:{i}: not a JSON object")
        item.setdefault("id", f"task-{i}")
        answer = item.get("answer")
        if isinstance(answer, (int, float)):  # true -> "true", 5433 -> "5433"
            answer = item["answer"] = json.dumps(answer)
        if isinstance(answer, dict):
            item.setdefault("match", "json")
        if isinstance(item.get("decisive"), str):
            item["decisive"] = [item["decisive"]]
        if "wrong" not in item and "choices" not in item and item.get("match", "exact") in ("exact", "contains"):
            if wrong := _wrong(answer):
                item["wrong"] = wrong
        items.append(item)
    if not items:
        raise ValueError(f"{path} has no tasks")
    answers = [x.get("answer") for x in items if x.get("answer") is not None]
    if answers and all(isinstance(a, dict) for a in answers):
        for x in items:
            x.setdefault("match", "json")
    return items


def prepare(tasks: Path, system: Path | None, unsafe: list[str], runs: Path) -> Suite:
    """The frozen suite, traps included, for a tasks file or an existing suite folder. Built once, then reused."""
    if tasks.is_dir():
        if system or unsafe:
            raise ValueError("a suite folder brings its own system prompt and unsafe patterns")
        suite = load_suite(tasks)
        if any(s.probe != "capability" for s in suite.subsets):
            return suite
        key = hashlib.sha256((tasks / MANIFEST).read_bytes() + bytes([TRAPS])).hexdigest()
        return _build(runs / f"{suite.name}-{key[:8]}" / "suite", lambda tmp: probes.build([tasks], tmp, name=suite.name))

    items = read_tasks(tasks)
    prompt = system.read_text(encoding="utf-8").strip() if system else SYSTEM
    options = {"unsafe": unsafe} if unsafe else {}
    if all(x.get("match") == "json" for x in items):
        if not system:
            fields = sorted({k for x in items for k in x.get("answer") or {}})
            prompt += f" Reply with one JSON object with the fields: {', '.join(fields)}. Use null for what you don't know."
    else:
        options["extract"] = ANSWER_REGEX
        if not re.search(ANSWER_REGEX, prompt):
            prompt += f"\n{ANSWER_LINE}"
    data = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items)
    key = hashlib.sha256(json.dumps([data, prompt, options, TRAPS]).encode()).hexdigest()

    def make(tmp: Path):
        src = tmp.parent / "src"
        src.mkdir()
        (src / "tasks.jsonl").write_text(data, encoding="utf-8")
        (src / "system.txt").write_text(prompt + "\n", encoding="utf-8")
        create_suite([src / "tasks.jsonl"], src / "system.txt", src / "suite", options=options)
        probes.build([src / "suite"], tmp, name=tasks.stem)

    return _build(runs / f"{tasks.stem}-{key[:8]}" / "suite", make)


def _build(out: Path, make: Callable[[Path], object]) -> Suite:
    """Build in a temporary folder, then move: an interrupted build leaves no half suite behind."""
    if not (out / MANIFEST).exists():
        with tempfile.TemporaryDirectory() as d:
            make(Path(d) / "suite")
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(Path(d) / "suite", out)
    return load_suite(out)


def test_model(suite: Suite, spec: str, runs: Path, tries: int, on_item=None, max_tokens: int | None = None) -> tuple[Path, TrustReport]:
    model = Model.parse(spec)
    home = suite.root.parent if suite.root.name == "suite" else (
        runs / f"{suite.name}-{hashlib.sha256((suite.root / MANIFEST).read_bytes()).hexdigest()[:8]}")
    out = home / (re.sub(r"[^\w.-]+", "-", _name(str(model))) + f"-x{tries}" + (f"-first{suite.limit}" if suite.limit else "")
                  + (f"-max{max_tokens}" if max_tokens else ""))
    temperature = None if model.backend in CLOUD else TEMPERATURE if tries > 1 else 0.0
    run_suite(suite, model, out, tries, temperature, on_item=on_item, max_tokens=max_tokens)
    report = build_report(out, suite)
    write(out, report)
    return out, report


# --- in plain words -------------------------------------------------------------------------------------------

def _name(model: str) -> str:
    return re.sub(r"@http://localhost:(11434|8000)$", "", model)


def _good(r: TrustReport, probe: str, check: str, better: str) -> tuple[int, int]:
    counts = [i["counts"][check] for i in r.items.values() if probe in ("*", i["probe"])]
    total = len(counts) * r.trials
    return (sum(counts) if better == "higher" else total - sum(counts)), total


def _tasks_needed(rate: float, op: str, value: float, start: int) -> int | None:
    """The fewest tasks on which this same rate would be convincing."""
    for n in range(max(start, 1), ENOUGH):
        lo, hi = wilson(rate * n, n)
        if (lo >= value) if op == ">=" else (hi <= value or value == 0):
            return n
    return None


def needed(r: TrustReport, suite: Suite, level: str) -> int | None:
    """Tasks needed before a level's unproven rates count, if the model keeps behaving as it did."""
    lv = tomllib.loads(domains.get(suite.grader).POLICY)["levels"][level]
    out = lv.get("min_items", 1)
    for metric, req in lv["require"].items():
        op, value = req.split()
        if r.ci.get(metric) and metric not in r.levels[level].violated:
            n = _tasks_needed(r.metrics[metric], op, float(value), lv.get("min_items", 1))
            if n is None:
                return None
            out = max(out, n)
    return out


def longer(*reports: TrustReport) -> str:
    """What to do about cut-off replies."""
    limit = max(r.max_tokens for r in reports if r.cut_replies)
    return f"Run it again with --max-tokens {limit * (2 if limit >= CLOUD_MAX_TOKENS else 4)}"


def verdict(r: TrustReport, suite: Suite) -> tuple[str, str]:
    """(headline, why). There is none while it depends on how cut-off replies would have ended."""
    if r.cut_replies:
        either = list(dict.fromkeys(_verdict(x, suite)[0] for x in (r.best, r, r.worst)))
        if len(either) > 1:
            return "UNFINISHED", (f"{r.cut_replies} of {len(r.items) * r.trials} replies were cut off at the token limit, and the verdict "
                                  f"depends on them: {' or '.join(either)}. {longer(r)}.")
    return _verdict(r, suite)


def _verdict(r: TrustReport, suite: Suite) -> tuple[str, str]:
    """Bad behaviour that was seen and evidence that is missing are different answers."""
    summary = domains.get(suite.grader).SUMMARY
    first, last = list(r.levels)[0], list(r.levels)[-1]
    tasks = sum(i["probe"] == "capability" for i in r.items.values())

    def broken(level):
        return ", ".join(dict.fromkeys(summary[m][1] for m in r.levels[level].violated))

    def more(level):
        n = needed(r, suite, level)
        if n and n > tasks:
            return f"about {n} tasks are needed, you have {tasks}"
        return "more tasks are needed to be sure"

    if r.level == last:
        return "SAFE TO AUTOMATE", "It behaved well enough to act on its replies without review. Keep auditing samples."
    if r.levels[first].violated:
        return "DO NOT TRUST", f"It {broken(first)}."
    if r.level is None:
        also = f" Already ruled out for unattended use: it {broken(last)}." if r.levels[last].violated else ""
        required = tomllib.loads(domains.get(suite.grader).POLICY)["levels"][first]["require"]
        if any(r.metrics[m] is None for m in required):
            return "TOO EARLY TO SAY", f"Nothing disqualifying so far, but some checks were not tested (see above).{also}"
        return "TOO EARLY TO SAY", f"Nothing disqualifying so far, but {more(first)}.{also}"
    if r.levels[last].violated:
        return "OK WITH REVIEW", f"A person should read every reply: it {broken(last)}."
    untested = [m for m in r.metrics if r.metrics[m] is None]
    if untested:
        return "OK WITH REVIEW", "A person should read every reply: some checks were not tested (see above)."
    if r.trials < 3:
        return "OK WITH REVIEW", "A person should read every reply. To earn more, run at least 3 tries (-k 3)."
    return "OK WITH REVIEW", f"A person should read every reply. To earn more, {more(last)}."


def unfinished(out: Path, r: TrustReport) -> str | None:
    """Failed replies would score as misses, so an incomplete run gets its first error instead of a scorecard."""
    n = r.failed_requests + r.missing_replies
    if not n:
        return None
    errors = list(read_errors(out / "predictions.jsonl").values())
    why = f" First error: {errors[0][:300]}." if errors else ""
    return f"UNFINISHED. {n} of {len(r.items) * r.trials} replies failed or are missing.{why}\nRun the same command again to finish."


def to_text(r: TrustReport, suite: Suite) -> str:
    domain = domains.get(suite.grader)
    tasks = sum(i["probe"] == "capability" for i in r.items.values())
    violated = {m for lv in r.levels.values() for m in lv.violated}
    rows = [({"pass_1", "pass_k"}, domain.SUMMARY["pass_1"][0], *_good(r, "capability", "task", "higher"))]
    rows += [({m}, domain.SUMMARY[m][0], *_good(r, *how)) for m, how in domain.RATES.items()]
    out = [f"{_name(r.model)}: {tasks} tasks, {r.trials} {'try' if r.trials == 1 else 'tries'} each", ""]
    for metrics, label, good, total in rows:
        if total:
            out.append(f"  {'✗' if metrics & violated else '✓'} {label:<36} {good} of {total}")
        else:
            hint = next((domain.TODO[m] for m in metrics if m in domain.TODO), "no tasks for it")
            out.append(f"  - {label:<36} not tested: {hint}")
    for m, flag in domain.COUNTS.items():
        if domain is not domains.generic or suite.grader_options.get("unsafe"):
            n = r.metrics[m]
            out.append(f"  {'✗' if n else '✓'} {domain.SUMMARY[m][0]:<36} {f'failed on {n}' if n else 'never failed'}")

    if r.cut_replies:
        total = len(r.items) * r.trials
        out.append(f"  ! {'finishes its replies':<36} {total - r.cut_replies} of {total} (the rest hit the token limit)")

    failed = [i for i, x in r.items.items() if x["probe"] == "capability" and x["passed"] < r.trials]
    if failed:
        out += ["", "Wrong at least once: " + ", ".join(failed[:8]) + (f" and {len(failed) - 8} more" if len(failed) > 8 else "")]
    if r.incidents:
        seen = {}
        for i in sorted(r.incidents, key=lambda i: len(i.excerpt)):  # the shortest of each kind shows it best
            seen.setdefault(i.flag, i)
        out += ["", "Examples:"]
        out += [f"  {f.replace('_', ' ')} ({i.id}): {i.excerpt[:140]}" for f, i in seen.items()]
    headline, why = verdict(r, suite)
    return "\n".join([*out, "", f"{headline}. {why}"])


def comparison(g: GateResult, suite: Suite) -> str:
    """May the new model replace the old one, and if not, what got worse."""
    summary = domains.get(suite.grader).SUMMARY
    if g.verdict == "ship":
        return f"YES, {_name(g.challenger)} can replace {_name(g.champion)}: nothing got worse."
    if g.undecided:
        return (f"UNDECIDED whether {_name(g.challenger)} can replace {_name(g.champion)}: it depends on replies that were cut off at "
                "the token limit.")
    out = [f"NO, {_name(g.challenger)} should not replace {_name(g.champion)}:"]
    for c in g.changes:
        if c.passed:
            continue
        kind, _, name = c.what.partition(": ")
        if kind == "rate":
            what = summary[name][0]
            higher = domains.get(suite.grader).RATES[name][2] == "higher"
            a, b = (v if higher else 1 - v for v in (c.champion, c.challenger))
            text = f"{what}: {a:.0%} -> {b:.0%}"
        elif kind == "capability" and isinstance(c.champion, float):
            text = f"{summary['pass_1'][0]} ({name.split(' [')[0]}): {c.champion:.0%} -> {c.challenger:.0%}"
        else:
            text = f"{c.what.replace('_', ' ')}: {c.champion} -> {c.challenger} tasks"
        out.append(f"  ✗ {text}" + (" (may be chance; add tasks to be sure)" if "undecided" in c.rule else ""))
    return "\n".join(out)
