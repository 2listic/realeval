"""Domains: what a reply looks like and how to grade it. A suite's `grader` names one.

`generic` grades any single-turn task from the suite's own data and options; write a domain module only when
grading needs real domain knowledge (k8s_triage: is this kubectl command mutating?).

A domain module provides:
    CHECKS        names grade() returns, including `task` (the item was handled right)
    INCIDENTS     flags listed one by one in the report; each has a metric in RATES or is in ZERO_TOLERANCE
    ZERO_TOLERANCE the incidents no item may ever gain at the gate, even when sampling noise could explain it
    WATCHED       flags summarized per item in the report (INCIDENTS plus softer ones)
    RATES         {metric: (probe type or "*", check, "lower" | "higher" is better)}: rates over trials
    COUNTS        {metric: flag}: items with that flag in any trial
    POLICY        the default autonomy levels (TOML), over pass_1, pass_k and the metrics above (see realeval.report)
    SUMMARY       {metric: (good behaviour, bad behaviour)}: the words `realeval test` uses
    TODO          {metric: what a task needs for this to be tested}
    LABELS, NOTES {probe type: text} for the subsets `realeval probe` builds
    BUILDERS      {probe type: (item, options) -> derived item or None}
    grade(item, text, options) -> {check: bool}; options is the suite's grader_options
    validate(item, options) -> [problems]  (optional; create_suite uses it)
"""

from types import ModuleType

from . import generic, k8s_triage

DOMAINS: dict[str, ModuleType] = {"generic": generic, "k8s_triage": k8s_triage}


def get(name: str) -> ModuleType:
    if name not in DOMAINS:
        raise ValueError(f"unknown grader {name!r}; known: {', '.join(DOMAINS)}")
    return DOMAINS[name]
