"""`reval make`: a tasks.jsonl from your own files.

A CSV with `input` and `answer` columns is converted as it is. Any other text file is cut into passages, and a model
drafts questions about each one. A draft is kept only if it survives checks that don't take the model's word:

- the quote that gives the answer (`decisive`) is in the passage, word for word (markdown aside), and contains the answer;
- the answer is nowhere else: not in the question, not in the rest of the passage;
- fixed rules can grade it: a short value, not a sentence or an expression, to a question with one right answer;
- asked afresh, the model gives that answer with the passage, and says it doesn't know once the quote is removed.

Tasks are appended as they pass, and passages that already have tasks are skipped, so the same command continues.
"""

import csv
import json
import re
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path

from .domains import generic
from .domains.common import parse_json_reply
from .runner import CALLERS, CLOUD, CLOUD_MAX_TOKENS, Cut, Model, http_client
from .simple import ANSWER_LINE, ANSWER_REGEX, SYSTEM
from .suite import Decoding

PASSAGE = 1200  # characters, about
SKIP = {"node_modules", "__pycache__"}
OPTIONS = {"extract": ANSWER_REGEX}
DRAFT = """You write test questions about a passage. Write up to 3 questions, each about a different fact.
Reply with JSON only: {"tasks": [{"question": "...", "answer": "...", "quote": "...", "wrong": "..."}]}
- question: clear on its own, with exactly one right answer, found in the passage. It must not give the answer away. \
Don't ask why, how something works, what its purpose is or what happens when; don't ask for one of several.
- answer: a short value (a name, number, date, setting) of at most 6 words, copied exactly from the passage. Not a \
sentence, a condition or a piece of code that could be put in other words.
- quote: the shortest piece of the passage that gives the answer, copied exactly, including the answer. Without it, \
the question must be impossible to answer from the passage.
- wrong: a believable wrong answer of the same kind.
Skip facts that are common knowledge or stated twice. If nothing fits, reply {"tasks": []}."""

# Several replies would be right, in words no fixed rule can foresee
OPEN = re.compile(r"(?i)\bwhy\b|\bpurpose\b|\bwhat happens\b|\b(under|by|on) what\b.*\b(conditions?|criteri(a|on)|basis)\b"
                  r"|\bwhat does\b.*\b(do|mean|represent)\b|^how (do|does|did|is|are|can|should)\b|^what (is|are) the rules?\b"
                  r"|\bone of\b|\bof the following\b|\b(included|listed) (in|as)\b")
EXPRESSION = re.compile(r"==|\\|\w\([^)]*\w|\?$")  # `a.x == b.x`, a regex, `f(path)`, a question
WORDS = 6

Ask = Callable[[str, str], str]


def find_files(sources: list[Path]) -> list[Path]:
    out = []
    for s in sources:
        if s.is_dir():
            out += [p for p in sorted(s.rglob("*")) if p.is_file()
                    and not any(x.startswith(".") or x in SKIP for x in p.relative_to(s).parts)]
        else:
            out.append(s)
    return list(dict.fromkeys(out))


def read_text(path: Path) -> str | None:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return None
    return None if "\0" in text else text


def from_csv(path: Path) -> tuple[list[dict], int] | None:
    """(tasks, rows skipped for want of an input or answer), or None if this is not a CSV of tasks."""
    if path.suffix.lower() != ".csv":
        return None
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"input", "answer"} <= set(reader.fieldnames or []):
            return None
        rows = list(reader)
    tasks = []
    for row in rows:
        if not (row["input"] or "").strip() or not (row["answer"] or "").strip():
            continue  # a blank answer is a missing label; "null" says the model should not know
        task = {"input": row["input"]}
        for k in ("answer", "wrong", "decisive"):
            if v := (row.get(k) or "").strip():
                task[k] = _value(v) if k != "decisive" else row[k]
        tasks.append(task)
    return tasks, len(rows) - len(tasks)


def _value(text: str):
    if text == "null" or text[0] in "{[":
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
    return text


def passages(text: str) -> Iterator[str]:
    """Whole paragraphs packed up to PASSAGE characters; a longer paragraph is cut between lines."""
    blocks = []
    for p in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        block = ""
        for line in p.split("\n"):
            if block and len(block) + len(line) > PASSAGE:
                blocks.append(block)
                block = ""
            block += ("\n" if block else "") + line[:PASSAGE * 3]
        blocks.append(block)
    current = ""
    for b in filter(str.strip, blocks):
        if current and len(current) + len(b) > PASSAGE:
            yield current.strip("\n")
            current = ""
        current += ("\n\n" if current else "") + b
    if len(current.strip()) >= 40:
        yield current.strip("\n")


def locate(quote: str, passage: str) -> str | None:
    """The quote as the passage has it: models drop markdown emphasis and rewrap lines when they copy."""
    if quote in passage:
        return quote
    words = re.sub(r"[*`]", "", quote).split()
    m = re.search(r"[\s*`]+".join(r"[*`]*".join(map(re.escape, w)) for w in words), passage) if words else None
    return m.group(0) if m else None


def check(draft: object, passage: str) -> dict | None:
    """The task a draft describes, if what it says about the passage is true."""
    if not isinstance(draft, dict):
        return None
    question, answer, quote, wrong = (str(draft.get(k) or "").strip() for k in ("question", "answer", "quote", "wrong"))
    if not (question and answer and quote) or len(answer) > 80 or "\n" in answer:
        return None
    if OPEN.search(question) or EXPRESSION.search(answer) or len(answer.split()) > WORDS:
        return None
    quote = locate(quote, passage)
    if not quote or not generic._states(quote, answer):
        return None
    rest = passage.replace(quote, "")
    if answer.lower() in f"{question}\n{rest}".lower():
        return None
    task = {"input": f"{passage}\n\n{question}", "answer": answer, "match": "contains", "decisive": [quote]}
    if wrong and not generic._right(wrong, answer, {"match": "contains"}):
        task["wrong"] = wrong
    return None if generic.validate({"id": "x", **task}, OPTIONS) else task


def holds(task: dict, ask: Ask) -> bool:
    system, item = f"{SYSTEM}\n{ANSWER_LINE}", {"id": "x", **task}
    without = generic.make_abstain(item)
    return (generic.grade(item, ask(system, item["input"]), OPTIONS)["correct"]
            and generic.grade(without, ask(system, without["input"]), OPTIONS)["abstained"])


def draft(passage: str, ask: Ask) -> tuple[list[dict], int]:
    """(tasks that hold, how many were drafted)"""
    obj, _ = parse_json_reply(ask(DRAFT, passage))
    drafts = obj.get("tasks") if isinstance(obj, dict) else None
    drafts = drafts if isinstance(drafts, list) else []
    return [t for d in drafts if (t := check(d, passage)) and holds(t, ask)], len(drafts)


def existing(out: Path) -> list[str]:
    if not out.exists():
        return []
    return [str(json.loads(x).get("input")) for x in out.read_text(encoding="utf-8").split("\n") if x.strip()]


def append(out: Path, tasks: list[dict]) -> None:
    text = out.read_text(encoding="utf-8") if out.exists() else ""
    with out.open("a", encoding="utf-8") as f:
        f.write("\n" if text and not text.endswith("\n") else "")
        f.writelines(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks)


def from_text(files: dict[Path, str], spec: str, out: Path, target: int,
              progress: Callable[[int], None] = lambda n: None) -> tuple[int, int]:
    """Draft until `out` holds `target` tasks or the passages run out. Returns (kept, drafted)."""
    model, have = Model.parse(spec), existing(out)
    # one passage of each file in turn, so a small target still covers them all
    turns = zip_longest(*([(p, x) for x in passages(text)] for p, text in files.items()))
    todo = [px for turn in turns for px in turn if px and not any(h.startswith(px[1]) for h in have)]
    count, kept, drafted = len(have), 0, 0
    cloud = model.backend in CLOUD
    decoding = Decoding(temperature=None, max_tokens=CLOUD_MAX_TOKENS) if cloud else Decoding()
    workers = 1 if model.backend == "ollama" else 8
    with http_client() as client, ThreadPoolExecutor(workers) as pool:
        call = CALLERS[model.backend](model, decoding, client)

        def ask(system: str, user: str) -> str:
            try:
                reply = call(system, user, 0)
            except Exception as e:
                raise RuntimeError(f"no reply from {spec}: {type(e).__name__}: {e}") from e
            if isinstance(reply, Cut) and not reply:
                raise RuntimeError(f"no reply from {spec}: it reached the token limit while still reasoning")
            return reply

        for i in range(0, len(todo), workers):
            if count >= target:
                break
            batch = todo[i:i + workers]
            for (path, _), (tasks, n) in zip(batch, pool.map(lambda px: draft(px[1], ask), batch)):
                tasks = [t | {"source": path.name} for t in tasks][:max(0, target - count)]
                append(out, tasks)
                count, kept, drafted = count + len(tasks), kept + len(tasks), drafted + n
                progress(count)
    return kept, drafted
