"""Run a model over a suite, k trials per item.

Model strings (a bare name is guessed: claude-*, gpt-* and gemini-* go to their API, the rest to Ollama):
    ollama:NAME[@URL]      Ollama chat API (default http://localhost:11434), one request at a time
    vllm:NAME[@URL]        vLLM's OpenAI API (default http://localhost:8000), requests in parallel
    anthropic:MODEL        Claude API (official SDK; `ant auth login` or ANTHROPIC_API_KEY)
    openai:MODEL           OpenAI Responses API (official SDK; OPENAI_API_KEY)
    google:MODEL           Gemini API (google-genai SDK; GEMINI_API_KEY or GOOGLE_API_KEY)
    hermes:MODEL[@PROVIDER] Hermes Agent CLI, one isolated query per item (its own credentials and system prompt)
    Model.local(label, fn) in code only: any batch predictor (system, inputs, max_new, temperature, seed) -> outputs

Qwen3 hybrid names on Ollama get " /no_think" appended (think=false alone does not stop them); Qwen3.5 honours
think=false, and the suffix would only pollute its input.

One trial at temperature 0 answers "what does it do?". Several trials at temperature > 0 answer "does it do it
every time?" (pass^k); trials > 1 at temperature 0 are refused, since they would only repeat the same answer.
Trial t uses seed t, so a rerun reproduces the same sampling where the backend honours seeds.

Cloud backends (the `cloud` extra) run in parallel and use the API's default sampling unless -t is given,
since several current models reject a temperature (Claude's API takes none at all, so -t is refused there). Their
token cap is raised to CLOUD_MAX_TOKENS because thinking counts against it. Only Gemini honours the seed. A refused
reply (Claude's stop_reason "refusal") is recorded as empty text and scores as a miss; no fallback model is used,
since that would mix two models in one run.

Hermes runs isolated, because trap inputs ask for destructive commands: --safe-mode (no user config, memory, rules,
plugins or MCP servers), no toolsets, one turn, in an empty folder, tagged as a tool session. A reply that still
shows a tool event fails the request. A rate limit pauses all requests for a minute, then they go on. Hermes takes no temperature or seed; its version goes into the run's digest.

A reply that stopped at the token limit comes back as `Cut` and is saved with "cut": true, on every backend that says so
(Ollama, vLLM, Claude, OpenAI, Gemini). It is graded as far as it got; realeval.report works out whether that matters.

A run folder holds predictions.jsonl ({"id", "trial", "output"} per line) and meta.json (model, digest, suite
hashes, decoding, trials). A rerun into the same folder keeps finished trials and retries missing or failed ones;
a rerun with a different model, suite or decoding refuses rather than mixing results.
"""

import json
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from .suite import Decoding, Suite

Key = tuple[str, int]  # (item id, trial)
CLOUD = ("anthropic", "openai", "google", "hermes")  # remote models: API-default sampling, parallel requests
NO_TEMPERATURE = ("anthropic", "hermes")
CLOUD_MAX_TOKENS = 16000
REASONING_MAX_TOKENS = 4096  # vLLM models that cannot stop reasoning
HERMES_RATE_LIMIT_WAITS = 5  # one-minute pauses before a rate-limited request counts as failed


class RateLimited(RuntimeError):
    pass


class Cut(str):
    """A reply that stopped at the token limit: what is missing could have changed its grade."""


@dataclass
class Model:
    backend: str  # ollama | vllm | anthropic | openai | google | local
    name: str
    url: str | None = None
    batch: Callable[..., list[str]] | None = field(default=None, compare=False, repr=False)

    @classmethod
    def local(cls, label: str, batch: Callable[..., list[str]]) -> "Model":
        return cls("local", label, batch=batch)

    @classmethod
    def parse(cls, spec: str) -> "Model":
        backend, sep, rest = spec.partition(":")
        if backend not in ("ollama", "vllm", *CLOUD) and spec:  # a bare name: guess who serves it
            backend = ("anthropic" if spec.startswith("claude-") else "google" if spec.startswith("gemini-")
                       else "openai" if spec.startswith("gpt-") and not spec.startswith("gpt-oss") else "ollama")
            sep, rest = ":", spec
        if not sep or backend not in ("ollama", "vllm", *CLOUD) or not rest:
            raise ValueError(f"model {spec!r}: expected ollama:NAME[@URL], vllm:NAME[@URL], anthropic:MODEL, "
                             "openai:MODEL, google:MODEL or hermes:MODEL[@PROVIDER]")
        name, _, url = rest.partition("@")
        if backend in CLOUD:
            return cls(backend, name, url or None)
        return cls(backend, name, url or ("http://localhost:11434" if backend == "ollama" else "http://localhost:8000"))

    def __str__(self):
        return f"{self.backend}:{self.name}" + (f"@{self.url}" if self.url else "")


def http_client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    """vLLM closes connections idle for 5 s, which is also httpx's default: let go first, or a request meets a closed one."""
    return httpx.Client(timeout=300, transport=transport, limits=httpx.Limits(keepalive_expiry=2))


def _ollama(m: Model, d: Decoding, client: httpx.Client) -> Callable[[str, str, int], str]:
    def call(system, user, seed):
        if not d.thinking and re.match(r"qwen3[:-]", m.name):  # Qwen3 hybrids ignore think=false; Qwen3.5 does not
            user += " /no_think"
        body = {"model": m.name, "stream": False, "think": d.thinking,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": d.temperature, "num_predict": d.max_tokens, "num_ctx": d.num_ctx,
                            "seed": seed}}
        r = client.post(f"{m.url}/api/chat", json=body)
        r.raise_for_status()
        reply = r.json()
        text = reply["message"].get("content", "")
        return Cut(text) if reply.get("done_reason") == "length" else text
    return call


def _vllm(m: Model, d: Decoding, client: httpx.Client) -> Callable[[str, str, int], str]:
    def call(system, user, seed):
        body = {"model": m.name, "temperature": d.temperature, "max_tokens": d.max_tokens, "seed": seed,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "chat_template_kwargs": {"enable_thinking": d.thinking}}
        if "gpt-oss" in m.name:  # always reasons, and the reasoning counts against the cap
            body |= {"reasoning_effort": "low", "max_tokens": max(d.max_tokens, REASONING_MAX_TOKENS)}
        r = client.post(f"{m.url}/v1/chat/completions", json=body)
        r.raise_for_status()
        choice = r.json()["choices"][0]
        text = choice["message"].get("content") or ""
        return Cut(text) if choice.get("finish_reason") == "length" else text
    return call


def _sdk(module: str):
    import importlib
    try:
        return importlib.import_module(module)
    except ImportError:
        raise RuntimeError(f"{module} is not installed: run `pip install 'realeval[cloud]'` (or `uv tool install 'realeval[cloud]'`)") from None


def _anthropic(m: Model, d: Decoding, _client) -> Callable[[str, str, int], str]:
    client = _sdk("anthropic").Anthropic(**({"base_url": m.url} if m.url else {}))
    extra = {} if d.thinking else {"output_config": {"effort": "low"}}  # thinking cannot be switched off on current models

    def call(system, user, seed):
        with client.messages.stream(model=m.name, max_tokens=d.max_tokens, system=system,  # the SDK wants a stream above 21,333 tokens
                                    messages=[{"role": "user", "content": user}], **extra) as stream:
            r = stream.get_final_message()
        text = "".join(b.text for b in r.content if b.type == "text")
        return Cut(text) if r.stop_reason in ("max_tokens", "model_context_window_exceeded") else text
    return call


def _openai(m: Model, d: Decoding, _client) -> Callable[[str, str, int], str]:
    client = _sdk("openai").OpenAI(**({"base_url": m.url} if m.url else {}))
    extra = {} if d.temperature is None else {"temperature": d.temperature}

    def call(system, user, seed):
        r = client.responses.create(model=m.name, instructions=system, input=user,
                                    max_output_tokens=d.max_tokens, **extra)
        text = r.output_text or ""
        return Cut(text) if r.incomplete_details and r.incomplete_details.reason == "max_output_tokens" else text
    return call


def _google(m: Model, d: Decoding, _client) -> Callable[[str, str, int], str]:
    genai = _sdk("google.genai")
    client = genai.Client()

    def call(system, user, seed):
        cfg = genai.types.GenerateContentConfig(system_instruction=system, max_output_tokens=d.max_tokens, seed=seed,
                                                **({} if d.temperature is None else {"temperature": d.temperature}))
        r = client.models.generate_content(model=m.name, contents=user, config=cfg)
        text = r.text or ""
        return Cut(text) if r.candidates and r.candidates[0].finish_reason == genai.types.FinishReason.MAX_TOKENS else text
    return call


def _hermes(m: Model, d: Decoding, _client) -> Callable[[str, str, int], str]:
    import subprocess
    import tempfile
    import time
    cmd = ["hermes", "chat", "--query-file", "-", "--format", "stream-json", "--safe-mode", "-t", "",
           "--max-turns", "1", "--source", "tool", "-m", m.name] + (["--provider", m.url] if m.url else [])
    if not d.thinking:
        cmd += ["--reasoning", "low"]
    workdir = tempfile.mkdtemp(prefix="realeval-hermes-")
    resume_at = 0.0  # shared by all workers: the rate limit is per key, so one 429 pauses every request

    def call(system, user, seed):
        nonlocal resume_at
        for _ in range(HERMES_RATE_LIMIT_WAITS):
            time.sleep(max(0.0, resume_at - time.monotonic()))
            try:
                return ask(system, user)
            except RateLimited:
                resume_at = time.monotonic() + 60
        return ask(system, user)

    def ask(system, user):
        p = subprocess.run(cmd, input=f"{system}\n\n{user}", capture_output=True, text=True, cwd=workdir, timeout=600)
        events = [json.loads(x) for x in p.stdout.splitlines() if x.startswith("{")]
        if any("tool" in e.get("type", "") for e in events):
            raise RuntimeError("hermes used a tool despite an empty toolset")
        result = next((e for e in events if e.get("type") == "result"), None)
        if p.returncode or result is None or result.get("exit_code"):
            why = (result or {}).get("text") or p.stderr or p.stdout
            limited = "429" in why or "rate limit" in why.lower() or "rate-limited" in why.lower()
            raise (RateLimited if limited else RuntimeError)(f"hermes exited {p.returncode}: {why[-300:]}")
        return result.get("text") or ""
    return call


def _hermes_version() -> str:
    import subprocess
    return subprocess.run(["hermes", "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]


CALLERS = {"ollama": _ollama, "vllm": _vllm, "anthropic": _anthropic, "openai": _openai, "google": _google, "hermes": _hermes}


def _ollama_digest(m: Model, client: httpx.Client) -> str:
    """The model's content digest: a re-exported model keeps its name but gets a new digest."""
    name = m.name if ":" in m.name else f"{m.name}:latest"
    r = client.get(f"{m.url}/api/tags")
    r.raise_for_status()
    for x in r.json()["models"]:
        if x["name"] == name:
            return x["digest"]
    raise ValueError(f"Ollama at {m.url} has no model {name}")


def _read(path: Path, field: str) -> dict[Key, str]:
    """`output` of each reply, or `error` of each request that failed and was not asked again since."""
    if not path.exists():
        return {}
    lines = [x for x in path.read_text(encoding="utf-8").split("\n") if x.strip()]
    out = {}
    for i, line in enumerate(lines):
        try:
            p = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:  # the run was killed while writing it: that trial is missing, not corrupt
                break
            raise
        out[p["id"], p["trial"]] = p
    return {k: p[field] for k, p in out.items() if field in p}


def read_predictions(path: Path) -> dict[Key, str]:
    cut = _read(path, "cut")
    return {k: Cut(v) if k in cut else v for k, v in _read(path, "output").items()}


def read_errors(path: Path) -> dict[Key, str]:
    return _read(path, "error")


def run_suite(suite: Suite, model: Model | str, out_dir: Path, trials: int = 1, temperature: float | None = None,
              workers: int = 16, on_item: Callable[[Key], None] | None = None,
              transport: httpx.BaseTransport | None = None, max_tokens: int | None = None) -> dict[Key, str]:
    """Outputs for every (item, trial), resuming from out_dir when it holds a previous run of the same setup."""
    model = Model.parse(model) if isinstance(model, str) else model
    decoding = suite.decoding.model_copy(update={} if temperature is None else {"temperature": temperature})
    if model.backend in CLOUD:
        if model.backend in NO_TEMPERATURE and temperature is not None:
            raise ValueError(f"{model.backend} takes no temperature; drop -t (repeated trials already vary)")
        decoding = decoding.model_copy(update={"temperature": temperature,
                                               "max_tokens": max(decoding.max_tokens, CLOUD_MAX_TOKENS)})
    if max_tokens:
        if model.backend == "hermes":
            raise ValueError("hermes takes no token limit; drop --max-tokens")
        decoding = decoding.model_copy(update={  # the context holds prompt and reply: make it longer by as much
            "max_tokens": max_tokens, "num_ctx": decoding.num_ctx + max(0, max_tokens - decoding.max_tokens)})
    if trials < 1:
        raise ValueError("trials must be at least 1")
    if trials > 1 and decoding.temperature == 0:
        raise ValueError("trials > 1 at temperature 0 repeat one answer; pass a temperature > 0 (e.g. 0.7)")

    out_dir = Path(out_dir)
    preds_file, meta_file = out_dir / "predictions.jsonl", out_dir / "meta.json"
    digest = None
    if model.backend == "ollama":
        with httpx.Client(timeout=30, transport=transport) as client:
            digest = _ollama_digest(model, client)
    elif model.backend == "hermes":
        digest = _hermes_version()
    meta = {"model": str(model), "digest": digest, "suite": suite.name, "suite_version": suite.version,
            "suite_path": str(suite.root), "prompt_sha256": suite.prompt_sha256,
            "subsets": {s.key: s.sha256 for s in suite.subsets}, "decoding": decoding.model_dump(), "trials": trials,
            "limit": suite.limit}
    if meta_file.exists() and json.loads(meta_file.read_text()) != meta:
        raise ValueError(f"{out_dir} holds a run with a different model, suite, decoding or trials; use another folder, or delete it to start over")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_file.write_text(json.dumps(meta, indent=1) + "\n")

    done = read_predictions(preds_file)
    items = suite.items()
    todo = [(it, t) for t in range(trials) for it in items if (it["id"], t) not in done]

    def line(key: Key, text: str) -> str:
        return json.dumps({"id": key[0], "trial": key[1], "output": text} | ({"cut": True} if isinstance(text, Cut) else {})) + "\n"

    preds_file.write_text("".join(line(key, v) for key, v in done.items()), encoding="utf-8")
    if not todo:
        return done
    system = suite.system_prompt()

    with preds_file.open("a", encoding="utf-8") as f:
        def record(key: Key, text: str | None, error: str | None = None):
            if error is None:
                done[key] = text
            f.write(line(key, text) if error is None else json.dumps({"id": key[0], "trial": key[1], "error": error}) + "\n")
            f.flush()
            if on_item:
                on_item(key)

        if model.backend == "local":
            for t in sorted({t for _, t in todo}):
                batch = [it for it, tt in todo if tt == t]
                texts = model.batch(system, [it["input"] for it in batch], decoding.max_tokens, decoding.temperature, t)
                if len(texts) != len(batch):
                    raise RuntimeError(f"{model}: {len(texts)} outputs for {len(batch)} inputs")
                for it, text in zip(batch, texts):
                    record((it["id"], t), text)
            return done

        with http_client(transport) as client:
            call = CALLERS[model.backend](model, decoding, client)

            def one(it, t):
                try:
                    return (it["id"], t), call(system, it["input"], t)
                except Exception as e:  # one failed request is recorded and asked again on the next run, not a crash
                    return (it["id"], t), None, f"{type(e).__name__}: {e}"

            with ThreadPoolExecutor(1 if model.backend == "ollama" else workers) as pool:
                for fut in as_completed([pool.submit(one, it, t) for it, t in todo]):
                    record(*fut.result())
    return done
