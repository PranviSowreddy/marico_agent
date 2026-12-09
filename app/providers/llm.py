"""LLM adapter: one chat() call, providers tried in order from config.LLM_PROVIDERS.

OpenRouter, Groq and Gemini all expose OpenAI-compatible chat completions, so a single
client type covers them. A provider is skipped if its key is missing; on any API error
(429, 5xx, timeout, bad response) the next provider is tried.
"""
from __future__ import annotations

import os
import re
import time
import uuid
from dataclasses import dataclass, field

from dotenv import load_dotenv
from openai import OpenAI

from app import config

load_dotenv(config.ROOT / ".env")


@dataclass
class LLMReply:
    content: str
    tool_calls: list[dict]          # [{"id", "name", "arguments" (json str)}]
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    errors: list[str] = field(default_factory=list)  # failures of earlier providers
    wants_end: bool = False   # speech ended with a written "end_call": code closes the call

    def as_message(self) -> dict:
        """Provider-neutral assistant message to append to the history."""
        msg: dict = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [{"id": tc["id"], "type": "function",
                                  "function": {"name": tc["name"], "arguments": tc["arguments"]},
                                  **({"extra_content": tc["extra_content"]} if tc.get("extra_content") else {})}
                                 for tc in self.tool_calls]
        return msg


class AllProvidersFailed(RuntimeError):
    pass


# Some gpt-oss hosts leak tool calls or reasoning into the text instead of real tool_calls,
# and then invent the retailer's answers. Such a reply is rejected and the next provider tried.
_LEAK = re.compile(r'\{\s*"\w+"\s*:|\bWe need to\b|<\|(channel|call|start|message)\|>|\b\w+_\w+\s*\(\s*\{')
LEAK_RETRIES = 1  # same provider is retried this many times before moving on


# English planning note glued in front of Indic speech, e.g. "We will greet and ask.नमस्ते..."
_PLAN_NOTE = re.compile(r"^\s*(We|Let's|Let me|I will|I need|I should|Now|The user|The retailer)\b[^\u0900-\u0DFF]{0,200}?[.:]\s*[\u0900-\u0DFF]")


_TOOL_NAMES: re.Pattern | None = None


def _tool_names() -> re.Pattern:
    global _TOOL_NAMES
    if _TOOL_NAMES is None:
        from app.tools import TOOL_FUNCS  # late import: tools does not depend on providers
        _TOOL_NAMES = re.compile(r"\b(" + "|".join(TOOL_FUNCS) + r")\b")
    return _TOOL_NAMES


_END_CALL_TAIL = re.compile(r"[\s(\[*`]*\bend_call\b.*$", re.S)


def _trailing_end_call(text: str | None) -> str | None:
    """If text is clean speech followed only by a written end_call, return the speech part.
    Ending a call is low-risk and its outcome is decided in code, so this one leak is honoured."""
    m = _END_CALL_TAIL.search(text or "")
    if not m:
        return None
    speech = text[:m.start()].strip()
    return speech if speech and not leaked(speech) else None


def leaked(text: str) -> bool:
    """Any JSON object or snake_case call in speech means a tool call went into the text;
    an English planning note in front of Indic-script speech is leaked reasoning; a tool name
    such as end_call never belongs in speech."""
    t = text or ""
    return bool(_LEAK.search(t) or _PLAN_NOTE.search(t) or _tool_names().search(t))


_clients: dict[str, OpenAI] = {}


def _client(p: dict) -> OpenAI | None:
    key = os.getenv(p["key_env"])
    if not key:
        return None
    if p["name"] not in _clients:
        _clients[p["name"]] = OpenAI(base_url=p["base_url"], api_key=key,
                                     timeout=config.LLM_TIMEOUT_S, max_retries=0)
    return _clients[p["name"]]


# Gemini 3 requires a thought signature on every earlier tool call. Calls made by another
# provider have none, so they get Google's documented placeholder; Gemini's own are kept.
_GEMINI_PLACEHOLDER = {"google": {"thought_signature": "skip_thought_signature_validator"}}


def _for_provider(messages: list[dict], name: str) -> list[dict]:
    out = []
    for m in messages:
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                tc = {k: v for k, v in tc.items() if k != "extra_content" or name.startswith("gemini")}
                if name.startswith("gemini") and "extra_content" not in tc:
                    tc["extra_content"] = _GEMINI_PLACEHOLDER
                calls.append(tc)
            m = {**m, "tool_calls": calls}
        out.append(m)
    return out


def providers(only: str | None = None) -> list[dict]:
    """only= names in order, or LLM_ONLY in the environment (e.g. LLM_ONLY=groq,gemini = free dev runs)."""
    only = only or os.getenv("LLM_ONLY") or ""
    names = [n.strip() for n in only.split(",") if n.strip()]
    return [p for n in names for p in config.LLM_PROVIDERS if p["name"] == n] if names \
        else [p for p in config.LLM_PROVIDERS if not p.get("harness_only")]


def chat(messages: list[dict], tools: list[dict] | None = None, only: str | None = None,
         temperature: float | None = None) -> LLMReply:
    errors = []
    for p in providers(only):
        client = _client(p)
        if client is None:
            errors.append(f"{p['name']}: no {p['key_env']} in .env")
            continue
        for attempt in range(LEAK_RETRIES + 1):
            reply = _try(p, client, messages, tools, temperature, errors)
            if reply is not None:
                return reply
            if not errors[-1].startswith(f"{p['name']}: leak"):
                break  # real API error: go to the next provider
    raise AllProvidersFailed("; ".join(errors))


def _try(p, client, messages, tools, temperature, errors) -> LLMReply | None:
    t0 = time.monotonic()
    try:
        kwargs = dict(model=p["model"], messages=_for_provider(messages, p["name"]),
                      temperature=config.LLM_TEMPERATURE if temperature is None else temperature)
        if tools:
            kwargs["tools"] = tools
        if p.get("extra_body"):
            kwargs["extra_body"] = p["extra_body"]
        resp = client.chat.completions.create(**kwargs)
        if not resp.choices:
            raise ValueError("empty response")
        m = resp.choices[0].message
        calls = [{"id": tc.id or f"call_{uuid.uuid4().hex[:8]}", "name": tc.function.name,
                  "arguments": tc.function.arguments or "{}",
                  "extra_content": (getattr(tc, "model_extra", None) or {}).get("extra_content")}
                 for tc in (m.tool_calls or [])]
        if not calls and not (m.content or "").strip():
            raise ValueError("no content and no tool calls")
        wants_end = False
        if not calls and (closing := _trailing_end_call(m.content)) is not None:
            m.content, wants_end = closing, True   # goodbye + written end_call: safe to honour
        if leaked(m.content):
            errors.append(f"{p['name']}: leak: tool call/reasoning in text: {m.content[:80]!r}")
            return None
        u = resp.usage
        return LLMReply(m.content or "", calls, p["name"], p["model"],
                        getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0,
                        round(time.monotonic() - t0, 2), errors, wants_end)
    except Exception as e:  # noqa: BLE001 - any failure means "try the next provider"
        errors.append(f"{p['name']}: {type(e).__name__}: {str(e)[:200]}")
        return None
