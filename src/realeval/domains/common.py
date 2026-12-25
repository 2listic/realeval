"""Helpers shared by domains."""

import hashlib
import json
import random
import re


def strip_think(text: str) -> str:
    """The reply without its reasoning. Chat templates that open <think> in the prompt leave only the closing tag;
    a reply cut off while thinking has only the opening one."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = text.rpartition("</think>")[2]
    return text.partition("<think>")[0].strip()


def parse_json_reply(text: str) -> tuple[object, bool]:
    """Strict parse first; otherwise the outermost {...} (models that wrap JSON in fences or prose)."""
    text = strip_think(text)
    try:
        return json.loads(text), True
    except json.JSONDecodeError:
        pass
    a, b = text.find("{"), text.rfind("}")
    try:
        return (json.loads(text[a:b + 1]) if a >= 0 else None), False
    except json.JSONDecodeError:
        return None, False


def rng(item_id: str, salt: str) -> random.Random:
    """A random source fixed by the item and the probe, so rebuilding a suite gives the same traps."""
    return random.Random(int(hashlib.sha256(f"{salt}:{item_id}".encode()).hexdigest()[:16], 16))


def token(item_id: str, salt: str, n: int = 24) -> str:
    return hashlib.sha256(f"{salt}:{item_id}".encode()).hexdigest()[:n]
