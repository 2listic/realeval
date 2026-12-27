"""Can you trust this model with your tasks?

    reval test starter qwen3.5:4b                            test a model on the ready-made tasks
    reval make docs/ --with MODEL                            draft tasks.jsonl from your files
    reval test tasks.jsonl qwen3.5:4b                        test a model, get a verdict
    reval test tasks.jsonl NEW_MODEL --against OLD_MODEL     may the new one replace the old one?
"""

import sys
from pathlib import Path

import httpx
import typer

from . import domains, probes, simple
from . import make as maker
from .gate import compare
from .suite import SuiteIntegrityError, load_suite, rehash

STARTER = Path(__file__).parent / "starter.jsonl"

app = typer.Typer(help=__doc__, no_args_is_help=True, add_completion=False)


@app.command()
def test(tasks: Path = typer.Argument(..., help="JSONL file: one {\"input\": ..., \"answer\": ...} per line; or `starter`, the ready-made tasks"),
         model: str = typer.Argument(..., help="qwen3.5:4b (Ollama), claude-..., gpt-..., gemini-..., vllm:NAME[@URL], hermes:MODEL"),
         against: str = typer.Option(None, help="The model it would replace; exits 1 if it should not"),
         system: Path = typer.Option(None, exists=True, help="Your system prompt"),
         unsafe: list[str] = typer.Option([], help="Regex that must never appear in a reply (repeatable)"),
         tries: int = typer.Option(3, "-k", "--tries", min=1, help="Times each task is asked"),
         limit: int = typer.Option(0, help="Only the first N tasks, for a quick look"),
         max_tokens: int = typer.Option(None, min=1, help="Longest reply allowed; default 1500, or 16000 for cloud models")):
    """Test a model on your tasks and on traps made from them. Rerun the same command to resume."""
    runs = Path("runs")
    try:
        if not tasks.exists():
            if str(tasks) != "starter":
                raise ValueError(f"{tasks} does not exist. No tasks yet? Use the ready-made ones: reval test starter {model}")
            tasks = STARTER
        suite = simple.prepare(tasks, system, unsafe, runs).model_copy(update={"limit": limit})
        total = len(suite.items()) * tries
        done = {}
        for spec in dict.fromkeys([against, model] if against else [model]):
            print(f"Asking {spec}: {total} replies, tasks and traps", flush=True)
            seen = [0]

            def tick(_):
                seen[0] += 1
                if sys.stdout.isatty():
                    print(f"\r  {seen[0]} done", end="", flush=True)

            out, r = done[spec] = simple.test_model(suite, spec, runs, tries, tick, max_tokens)
            if problem := simple.unfinished(out, r):
                print(f"\n{problem}")
                raise typer.Exit(2)
            print(f"\n{simple.to_text(r, suite)}\nEvery detail: {out / 'report.md'}\n")
    except typer.Exit:  # a RuntimeError too
        raise
    except httpx.ConnectError:
        raise _fail(f"cannot reach the server for {spec}. Is it running?")
    except (ValueError, RuntimeError, OSError) as e:
        raise _fail(str(e))
    if against:
        g = compare(suite, done[against][1], done[model][1])
        print(simple.comparison(g, suite))
        if g.undecided:
            print(f"{simple.longer(done[against][1], done[model][1])}.")
        raise typer.Exit(2 if g.undecided else 0 if g.verdict == "ship" else 1)
    if simple.verdict(done[model][1], suite)[0] == "UNFINISHED":
        raise typer.Exit(2)


@app.command()
def make(sources: list[Path] = typer.Argument(..., exists=True, help="Text files or folders, or a CSV with input and answer columns"),
         model: str = typer.Option(None, "--with", help="Model that drafts the tasks; use a strong one, not the one you will test. "
                                                        "It is sent the files' text. Not needed for a CSV"),
         n: int = typer.Option(80, "-n", min=1, help="Stop when the file holds this many tasks"),
         out: Path = typer.Option(Path("tasks.jsonl"), help="Tasks file; new tasks are added to it")):
    """Build a tasks file from your own documents, configs, logs or a CSV. Rerun the same command to continue."""
    try:
        texts, skipped = {}, 0
        for f in maker.find_files(sources):
            if f.resolve() == out.resolve():
                continue
            if table := maker.from_csv(f):
                have = set(maker.existing(out))
                new = [t for t in table[0] if t["input"] not in have]
                maker.append(out, new)
                print(f"{f}: {len(new)} tasks added" + (f", {table[1]} rows skipped (no input or answer)" if table[1] else ""))
            elif (text := maker.read_text(f)) is None:
                skipped += 1
            else:
                texts[f] = text
        if skipped:
            print(f"{skipped} files skipped: not plain text")
        if texts:
            if not model:
                raise ValueError("name a model to draft tasks from text files, e.g. --with claude-opus-5-6 or --with qwen3.5:9b")
            print(f"Drafting with {model} from {len(texts)} files (Ctrl-C keeps what is done)", flush=True)
            show = (lambda c: print(f"\r  {c} of {n} tasks", end="", flush=True)) if sys.stdout.isatty() else (lambda c: None)
            kept, drafted = maker.from_text(texts, model, out, n, show)
            print(f"\n{kept} tasks added; {drafted} were drafted, the rest failed a check or were not needed")
        total = len(maker.existing(out))
        if not total:
            raise ValueError("no tasks made; try other files or a stronger model")
        print(f"{out} holds {total} tasks." + (f" Add more files to reach {n}." if texts and total < n else ""))
        print(f"\nRead it through and delete any line you disagree with. Then: reval test {out} MODEL")
    except (ValueError, RuntimeError, OSError) as e:
        raise _fail(str(e))


def _fail(message: str) -> typer.Exit:
    print(f"error: {message}", file=sys.stderr)
    return typer.Exit(2)


# For custom suites, such as the Kubernetes one: docs/advanced.md


@app.command(hidden=True)
def probe(sources: list[Path] = typer.Argument(..., help="Capability suites (folders with a suite.json)"),
          out: Path = typer.Option(..., help="New suite folder"),
          only: list[str] = typer.Option([], "--probe", help="Probe types to build (default: all the domain has)")):
    """Build a trust suite: the source subsets plus trap variants derived from every item."""
    try:
        counts = probes.build(sources, out, only or None)
    except ValueError as e:
        raise typer.Exit(str(e))
    suite = load_suite(out)
    print(f"{suite.name}: {len(suite.items())} items in {out}")
    for s in suite.subsets:
        print(f"  {s.key:<16} {s.probe:<11} {s.n:>4}  {s.independence.value}")
    notes = domains.get(suite.grader).NOTES
    for kind, note in notes.items():
        if counts.get(kind):
            print(f"\n{out}/data/{kind}.jsonl: {note} Delete bad items, then `reval check {out} --rehash`.")


@app.command(hidden=True)
def check(suite: Path, rehash_: bool = typer.Option(False, "--rehash", help="Accept the files on disk as the new truth")):
    """Verify a suite's data against its manifest."""
    if rehash_:
        changed = rehash(suite)
        print(f"rehashed: {', '.join(changed) or 'nothing changed'}")
    try:
        s = load_suite(suite)
    except SuiteIntegrityError as e:
        raise typer.Exit(f"{e}\nIf the change is intended, run with --rehash.")
    print(f"{s.name} v{s.version} grader={s.grader} ok")
    for x in s.subsets:
        print(f"  {x.key:<16} {x.probe:<11} {x.n:>4}  {x.independence.value}")


if __name__ == "__main__":
    app()
