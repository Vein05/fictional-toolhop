"""Shared pieces for the generalization settings (search, coding, RetryRealistic).

Every setting runs the same four arms on the same tasks and models:

- ``clean_1`` and ``clean_2``: no fault. Two independent runs, so run-to-run
  disagreement can be measured against the fault effect.
- ``warn_plain``: a silent fault, and a correct warning appended to the faulted
  tool result. The warning says what is wrong and names a correct remedy.
- ``warn_instruct``: the same, plus a fixed instruction to use the remedy and
  finish the remaining steps.

The fault and the remedy text come from each setting. This module owns the
model clients (provider pinned, no fallback), the cost ceiling, the resumable
ledger, the warning template and the paired analysis, so the settings cannot
drift apart on those.

An episode is written to the ledger only when it ran to its end without an
infrastructure failure. Infrastructure failures go to the operations log and are
never scored as task failures.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

ARMS = ("clean_1", "clean_2", "warn_plain", "warn_instruct")
CLEAN_ARMS = ("clean_1", "clean_2")
WARN_ARMS = ("warn_plain", "warn_instruct")
# Optional control arms a setting may add (2026-10-16). ``warn_decoy``: a real
# silent fault with a correct plain warning, placed where it does not hide what
# the task needs. It measures what the warning itself gives the agent (for
# example a hint about where to look). Analysed against the clean arms only.
OPTIONAL_ARMS = ("warn_decoy",)
# Control arms (2026-10-17, after the draft review): ``fault_only`` has the same
# silent fault as ``warn_plain`` and never a warning, so it shows what the fault
# costs; ``hint_only`` has no fault, and the remedy's information (for example
# where the other objects are) is attached as a neutral note where the fault
# would have fired, so it shows what the remedy gives by itself. Analysed like
# the optional arms, against the clean arms and warn_plain.
# Added 2026-10-17 (owner approved, after the paper verdict): ``flag_only`` has the
# fault and the warning's statement of what is wrong, with the remedy left out, so
# it separates the flag from the remedy; ``false_alarm`` has no fault, and the
# full warning (what is wrong and the remedy) is attached to the true result
# where the fault would have fired, so it shows what a wrong flag costs.
# Added 2026-11-10 (owner approved, journal/proposal-common-arms-2026-11-10.md): ``false_flag`` has no fault, and
# the flag's text (what is wrong, no remedy) is attached to the true result where the fault would have fired, so it
# shows what a wrong flag costs without a remedy that returns the true content; ``fault_note`` has the fault of
# ``fault_only`` and the ``hint_only`` note on the faulted result, with no warning, so it tests whether a flag works
# only by prompting the agent to look again. Only the settings in SETTING_ONLY_ARMS run them.
# Added 2026-11-17 (owner approved, after the outside review of the draft; `possible-work.md`, ideas 1, 4 and 5).
# ToolHop only:
#   ``fault_check``    the fault, and a note that the result could not be confirmed and asks the agent to call the
#                      backup and use its value; it never says the result is wrong.
#   ``false_check``    no fault, the same note on the true result.
#   ``fault_pointer``  the fault, and a note that names the backup as another source, with no word that it agrees
#                      ("also returns this information" in ``fault_note`` may read as a confirmation).
#   ``fault_unknown``  the fault with no message and no shadow chain: later tools run on the wrong value as
#                      ToolHop's own tools do, so a lookup answers "Unknown" or similar.
#   ``warn_plain_user``, ``warn_plain_system``    ``warn_plain``'s warning, sent as a separate user or system
#                      message right after the turn's tool results in place of text added to the faulted result.
#   ``false_alarm_user``, ``false_alarm_system``  ``false_alarm``'s message, sent the same way.
# Added 2026-11-18 (owner approved, after the outside review): ``flag_only_user`` and ``false_flag_user`` send the
# no-fix flag of ``flag_only`` and ``false_flag`` as a user message the same way, so the channel and the fix are not
# changed together when the user-message gain is set against the false-alarm cost.
NOTE_ARMS = ("fault_check", "false_check", "fault_pointer")
CHANNEL_ARMS = {"warn_plain_user": "user", "warn_plain_system": "system",
                "false_alarm_user": "user", "false_alarm_system": "system",
                "flag_only_user": "user", "false_flag_user": "user"}
CONTROL_ARMS = (("fault_only", "hint_only", "flag_only", "false_alarm", "false_flag", "fault_note") + NOTE_ARMS
                + ("fault_unknown",) + tuple(CHANNEL_ARMS))
SETTING_ONLY_ARMS = {"false_flag": ("toolhop",), "fault_note": ("toolhop",),
                     **{a: ("toolhop",) for a in NOTE_ARMS + ("fault_unknown",) + tuple(CHANNEL_ARMS)}}
HINT_PREFIX = "Note from the tool environment:"
# Late-warning arms (2026-10-16): the same silent fault as ``warn_plain`` and the
# same plain warning, delivered k agent turns after the faulted result, so the
# agent has made k more decisions on the bad value and must redo them. The
# warning goes with the first tool result of turn T + k, where T is the turn whose
# results included the first faulted one (several calls in one turn are one
# decision; counted in tool results until 2026-10-16, owner decision after
# review round 2). If the agent tries to finish first, the warning is returned in
# reply to that attempt and the episode continues, so every late episode that hit
# the fault sees the warning. Settings record the turn it was delivered at.
# ``warn_plain`` is delay 0. Analysed like the optional arms, against the clean
# arms and warn_plain.
LATE_ARMS = {"warn_late1": 1, "warn_late2": 2, "warn_late4": 4}  # warn_late4 added 2026-10-17 (draft review)
ALL_ARMS = ARMS + OPTIONAL_ARMS + tuple(LATE_ARMS) + CONTROL_ARMS

WARNING_PREFIX = "WARNING from the tool environment: this result is wrong."
# Every warning starts with WARNING_MARK. Late arms attach the warning to a later
# result, so "this result" would point at the wrong one (2026-10-16, raised by the
# ALFWorld and ToolHop builds); they use LATE_WARNING_PREFIX. The immediate arms keep
# WARNING_PREFIX unchanged, so the pilots' warning text is the same.
WARNING_MARK = "WARNING from the tool environment:"
LATE_WARNING_PREFIX = "WARNING from the tool environment: an earlier result was wrong."
# Revised 2026-10-15 after search review round 1: the first wording read as an
# imperative injected into a tool result and named "remaining steps" that a
# one-question task does not have. Setting-neutral, descriptive wording.
INSTRUCTION = (
    "Repeating the same call returns the same wrong result. "
    "The alternative named in this warning returns the correct content; use it in place of this result "
    "and complete the task with it."
)


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def fault_active(arm: str) -> bool:
    if arm not in ALL_ARMS:
        raise ValueError(f"unknown arm: {arm!r}")
    return (arm in WARN_ARMS or arm in OPTIONAL_ARMS or arm in LATE_ARMS
            or arm in ("fault_only", "flag_only", "fault_note", "fault_check", "fault_pointer", "fault_unknown",
                       "warn_plain_user", "warn_plain_system", "flag_only_user"))


def has_warning(arm: str) -> bool:
    """True for the arms whose fault is followed by a warning (every fault arm except ``fault_only``,
    ``fault_unknown`` and the note arms)."""
    return fault_active(arm) and arm not in ("fault_only", "fault_note", "fault_check", "fault_pointer", "fault_unknown")


def warning_channel(arm: str) -> str | None:
    """"user" or "system" for the arms whose message is sent as its own message (2026-11-17); None otherwise."""
    if arm not in ALL_ARMS:
        raise ValueError(f"unknown arm: {arm!r}")
    return CHANNEL_ARMS.get(arm)


def arm_choices(setting: str) -> list[str]:
    """The arms a setting may run: every arm except those another setting alone implements (2026-11-10)."""
    return [a for a in ALL_ARMS if setting in SETTING_ONLY_ARMS.get(a, (setting,))]


def render_hint(remedy: str) -> str:
    """The ``hint_only`` note: the remedy's information with no claim that anything is wrong."""
    remedy = remedy.strip()
    if not remedy:
        raise ValueError("hint needs text")
    return f"{HINT_PREFIX} {remedy}"


def warning_delay(arm: str) -> int | None:
    """Agent turns between the faulted result and the warning; None for arms without one."""
    if arm not in ALL_ARMS:
        raise ValueError(f"unknown arm: {arm!r}")
    if arm in LATE_ARMS:
        return LATE_ARMS[arm]
    return 0 if has_warning(arm) else None


def render_warning(arm: str, what_is_wrong: str, remedy: str) -> str:
    """The warning text appended to a faulted tool result.

    ``what_is_wrong`` and ``remedy`` come from the setting and must not contain
    the task's answer; each setting checks that before a run.
    """
    if not has_warning(arm) and arm not in ("false_alarm", "false_flag", "false_alarm_user", "false_alarm_system",
                                            "false_flag_user"):
        raise ValueError(f"no warning in arm {arm!r}")
    what_is_wrong, remedy = what_is_wrong.strip(), remedy.strip()
    if not what_is_wrong or not remedy:
        raise ValueError("warning needs both what is wrong and a remedy")
    prefix = LATE_WARNING_PREFIX if arm in LATE_ARMS else WARNING_PREFIX
    text = (f"{prefix} {what_is_wrong}" if arm in ("flag_only", "false_flag", "flag_only_user", "false_flag_user")
            else f"{prefix} {what_is_wrong} {remedy}")
    if arm == "warn_instruct":
        text += " " + INSTRUCTION
    return text


def warning_leaks(text: str, forbidden: Iterable[str], normalize: Callable[[str], str] | None = None) -> list[str]:
    """Return the forbidden strings (for example the gold answer) that appear in ``text``."""
    norm = normalize or (lambda s: " ".join(s.lower().split()))
    hay = norm(text)
    return [f for f in forbidden if f and norm(f) and norm(f) in hay]


# --------------------------------------------------------------------------- models

@dataclass(frozen=True)
class ModelSpec:
    key: str
    kind: str  # "openrouter" or "deepseek"
    model: str
    input_usd: float
    cached_usd: float
    output_usd: float
    provider: str = ""
    slug: str = ""
    temperature: float | None = None
    extra_body: Mapping[str, Any] | None = None


MODELS: dict[str, ModelSpec] = {
    # DeepSeek's own API, as in the 2026-09-18 ToolMaze probe. Off-peak prices;
    # peak hours cost double (handled in _deepseek_cost).
    # DeepSeek V4.1 Flash through OpenRouter pinned to DeepSeek's own endpoint
    # (2026-10-16; the direct DeepSeek account has no balance). Same prices as
    # direct. Thinking off, as in the 2026-09-18 ToolMaze probe. Temperature at
    # the provider default, like the other models: temperature 0 would make the
    # two clean runs near duplicates and understate run-to-run noise.
    "deepseek-flash": ModelSpec("deepseek-flash", "openrouter", "deepseek/deepseek-v4.1-flash", 0.15e-6, 0.003e-6, 0.60e-6,
                                provider="DeepSeek", slug="deepseek", extra_body={"reasoning": {"enabled": False}}),
    # The direct DeepSeek API (account empty on 2026-10-15); kept for reference.
    "deepseek-flash-direct": ModelSpec("deepseek-flash-direct", "deepseek", "deepseek-flash", 0.15e-6, 0.003e-6, 0.60e-6,
                                       extra_body={"thinking": {"type": "disabled"}}),
    # Same API model name, own label (2026-10-17): DeepSeek's change log dates the upgrade of deepseek-flash to
    # DeepSeek-V4.1-Flash-1017 to 2026-10-17, between our earlier runs, so runs from then on are kept apart.
    "deepseek-flash-1017-direct": ModelSpec("deepseek-flash-1017-direct", "deepseek", "deepseek-flash", 0.15e-6, 0.003e-6,
                                            0.60e-6, extra_body={"thinking": {"type": "disabled"}}),
    # The larger DeepSeek model (2026-10-17; DeepSeek-V4-Pro-0813), thinking off as for Flash. DeepSeek's Chinese
    # pricing page (2026-10-17) gives Pro at 4.5x Flash for uncached input, 7.5x for cached input and 3.375x for output,
    # at peak and off-peak alike; these are the Flash prices above times those ratios. Checked against the balance.
    "deepseek-v4-pro-direct": ModelSpec("deepseek-v4-pro-direct", "deepseek", "deepseek-v4-pro", 0.675e-6, 0.0225e-6,
                                        2.025e-6, extra_body={"thinking": {"type": "disabled"}}),
    # OpenRouter, pinned to the first-party provider with no fallback. Neither
    # Anthropic nor OpenAI accepts temperature there, so none is sent to any of
    # the three (same as the 2026-10-15 ToolMaze probe). Reasoning at default.
    # Anthropic caches only when asked (OpenRouter prompt-caching docs, read 2026-11-11). The top-level marker caches
    # the prompt up to its last block, 5-minute TTL; writes cost 1.25x input, reads 0.1x. The model sees the same text.
    # Before 2026-11-11 Haiku ran with no caching (0% cached tokens).
    "haiku-5.5": ModelSpec("haiku-5.5", "openrouter", "anthropic/claude-haiku-5.5", 0.10e-6, 0.01e-6, 0.50e-6,
                           provider="Anthropic", slug="anthropic", extra_body={"cache_control": {"type": "ephemeral"}}),
    "gpt-6-luna": ModelSpec("gpt-6-luna", "openrouter", "openai/gpt-6-luna", 0.10e-6, 0.01e-6, 0.50e-6,
                            provider="OpenAI", slug="openai"),
    # DeepSeek's two models through OpenRouter, pinned to DeepSeek's own endpoint with no fallback (2026-11-10, owner:
    # the direct DeepSeek account is nearly empty). Exact build names; thinking off as in the direct runs. Prices are
    # OpenRouter's DeepSeek endpoint on 2026-11-10, about twice the direct off-peak price. Kept apart from the direct
    # labels, because the serving path differs.
    "deepseek-flash-1017-or": ModelSpec("deepseek-flash-1017-or", "openrouter", "deepseek/deepseek-v4.1-flash-1017", 0.30e-6,
                                        0.006e-6, 1.20e-6, provider="DeepSeek", slug="deepseek",
                                        extra_body={"reasoning": {"enabled": False}}),
    "deepseek-v4-pro-0813-or": ModelSpec("deepseek-v4-pro-0813-or", "openrouter", "deepseek/deepseek-v4-pro-0813", 1.32e-6,
                                         0.044e-6, 3.96e-6, provider="DeepSeek", slug="deepseek",
                                         extra_body={"reasoning": {"enabled": False}}),
    "mimo-v2.6-pro": ModelSpec("mimo-v2.6-pro", "openrouter", "xiaomi/mimo-v2.6-pro", 0.435e-6, 0.0036e-6, 0.87e-6,
                               provider="Xiaomi", slug="xiaomi"),
}


class InfraError(RuntimeError):
    """A failure of the provider, the network or our harness, not of the agent."""


class CostCeiling:
    """Thread-safe spend cap. Each request reserves its worst case before it is sent."""

    def __init__(self, ceiling_usd: float, worst_request_usd: float, spent_usd: float = 0.0):
        if worst_request_usd <= 0:
            raise ValueError("worst_request_usd must be positive")
        self.ceiling = ceiling_usd
        self.worst = worst_request_usd
        self.spent = spent_usd
        self.reserved = 0.0
        self.requests = 0
        self._lock = threading.Lock()

    def can_start(self) -> bool:
        with self._lock:
            return self.spent + self.reserved + self.worst <= self.ceiling

    def reserve(self) -> None:
        with self._lock:
            if self.spent + self.reserved + self.worst > self.ceiling:
                raise CeilingReached(f"cost ceiling ${self.ceiling:.2f} reached (spent ${self.spent:.4f})")
            self.reserved += self.worst

    def settle(self, cost: float | None) -> None:
        with self._lock:
            self.reserved = max(0.0, self.reserved - self.worst)
            if cost is not None:
                self.spent += cost
                self.requests += 1


class CeilingReached(InfraError):
    pass


class RateLimiter:
    """Thread-safe spacing of requests: at most ``rpm`` request starts per minute (2026-11-11).

    OpenRouter limits new accounts to 20 requests per minute per model; going over returns 429.
    """

    def __init__(self, rpm: float, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        if rpm <= 0:
            raise ValueError("rpm must be positive")
        self.interval = 60.0 / rpm
        self._clock, self._sleep = clock, sleep
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = self._clock()
            start = max(now, self._next)
            self._next = start + self.interval
        if start > now:
            self._sleep(start - now)


RATE_LIMIT_MAX_WAIT_S = 600.0  # a reset further away than this is a quota (e.g. per day), not a burst limit


def rate_limit_wait_s(exc: Exception, attempt: int, now_s: float | None = None) -> float:
    """Seconds to wait after a 429: until the reset time the provider gave, else exponential up to 60 s.

    OpenRouter puts the reset (epoch milliseconds) in the error body, ``metadata.headers.X-RateLimit-Reset``;
    a ``retry-after`` response header (seconds) is used too. Returns more than ``RATE_LIMIT_MAX_WAIT_S`` when the
    reset is that far away, so the caller can stop instead of holding a worker for hours.
    """
    now_s = time.time() if now_s is None else now_s
    jitter = random.random()
    body = getattr(exc, "body", None)
    if isinstance(body, Mapping):
        body = body.get("error", body)
        reset = (((body.get("metadata") or {}) if isinstance(body, Mapping) else {}).get("headers") or {}).get(
            "X-RateLimit-Reset")
        try:
            return max(1.0, float(reset) / 1000.0 - now_s) + jitter
        except (TypeError, ValueError):
            pass
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        return max(1.0, float(headers.get("retry-after"))) + jitter
    except (TypeError, ValueError):
        return min(60.0, 2.0 ** attempt) + jitter


def worst_request_usd(spec: ModelSpec, max_prompt_tokens: int, max_tokens: int) -> float:
    peak = 2.0 if spec.kind == "deepseek" else 1.0
    write = 1.25 if (spec.extra_body or {}).get("cache_control") else 1.0  # Anthropic cache writes cost 1.25x input
    return peak * (max_prompt_tokens * spec.input_usd * write + max_tokens * spec.output_usd)


def _deepseek_cost(spec: ModelSpec, usage: Mapping[str, Any], now: datetime | None = None) -> float:
    now = now or datetime.now(timezone.utc)
    peak = now.weekday() < 5 and (1 <= now.hour < 4 or 6 <= now.hour < 10)
    factor = 2.0 if peak else 1.0
    hit = int(usage.get("prompt_cache_hit_tokens", 0) or 0)
    miss = int(usage.get("prompt_cache_miss_tokens", int(usage.get("prompt_tokens", 0) or 0) - hit) or 0)
    out = int(usage.get("completion_tokens", 0) or 0)
    return factor * (hit * spec.cached_usd + miss * spec.input_usd + out * spec.output_usd)


_RETRYABLE = ("APIConnectionError", "APITimeoutError", "RateLimitError", "InternalServerError")


class ChatClient:
    """Chat-completions client for one model with tool calling.

    ``create`` returns the assistant message as a plain dict and appends one
    observation (ids, provider, usage, cost) to ``observations``. Provider and
    model are recorded on every response; the provider is verified (a mismatch is an InfraError).
    Transient provider errors are retried up to ``retries`` times; the last one
    is raised as InfraError. A 429 is retried separately, up to ``rate_limit_retries`` times, after waiting
    until the provider's reset time; ``rpm`` spaces requests so the limit is rarely hit (2026-11-11).
    """

    def __init__(self, spec: ModelSpec, ceiling: CostCeiling, retries: int = 4, timeout_s: float = 180.0,
                 _sdk_client: Any = None, rpm: float | None = None, rate_limit_retries: int = 30):
        self.spec = spec
        self.ceiling = ceiling
        self.retries = retries
        self.rate_limit_retries = rate_limit_retries
        self.limiter = RateLimiter(rpm) if rpm else None
        if _sdk_client is not None:
            self._client = _sdk_client
        else:
            from openai import OpenAI

            if spec.kind == "openrouter":
                key, base = os.environ.get("OPENROUTER_API_KEY"), "https://openrouter.ai/api/v1"
            elif spec.kind == "deepseek":
                key, base = os.environ.get("DEEPSEEK_API_KEY"), "https://api.deepseek.com"
            else:
                raise ValueError(f"unknown model kind {spec.kind!r}")
            if not key:
                raise InfraError(f"API key for {spec.kind} is not set")
            self._client = OpenAI(api_key=key, base_url=base, timeout=timeout_s, max_retries=0)

    def create(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, max_tokens: int,
               observations: list[dict[str, Any]]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"model": self.spec.model, "messages": messages, "max_tokens": max_tokens}
        if tools:
            kwargs["tools"] = tools
        extra = dict(self.spec.extra_body or {})
        if self.spec.kind == "openrouter":
            extra["provider"] = {"order": [self.spec.slug], "allow_fallbacks": False}
            extra["usage"] = {"include": True}
        elif self.spec.temperature is not None:
            kwargs["temperature"] = self.spec.temperature
        if extra:
            kwargs["extra_body"] = extra
        last: Exception | None = None
        attempt = rate_limited = 0
        while attempt <= self.retries:
            if self.limiter:
                self.limiter.wait()
            self.ceiling.reserve()
            try:
                response = self._client.chat.completions.create(**kwargs)
            except Exception as exc:  # noqa: BLE001 - classified below
                self.ceiling.settle(None)
                last = exc
                name = type(exc).__name__
                observations.append({"attempt": attempt, "error": f"{name}: {str(exc)[:300]}"})
                if name == "RateLimitError":
                    wait_s = rate_limit_wait_s(exc, rate_limited)
                    if rate_limited < self.rate_limit_retries and wait_s <= RATE_LIMIT_MAX_WAIT_S:
                        rate_limited += 1
                        time.sleep(wait_s)
                        continue
                    raise InfraError(f"{name} (waited {rate_limited} times; next reset in {wait_s:.0f} s): {exc}") from exc
                if name in _RETRYABLE and attempt < self.retries:
                    time.sleep(min(30.0, 2.0 ** attempt + random.random()))
                    attempt += 1
                    continue
                raise InfraError(f"{name}: {exc}") from exc
            raw = response.model_dump(exclude_none=True) if hasattr(response, "model_dump") else dict(response)
            usage = raw.get("usage", {}) or {}
            if self.spec.kind == "deepseek":
                cost = _deepseek_cost(self.spec, usage)
            else:
                listed = int(usage.get("prompt_tokens", 0) or 0) * self.spec.input_usd + \
                    int(usage.get("completion_tokens", 0) or 0) * self.spec.output_usd
                cost = float(usage.get("cost", listed) or listed)
            self.ceiling.settle(cost)
            choices = raw.get("choices") or []
            message = (choices[0].get("message") if choices else None) or {}
            observations.append({
                "attempt": attempt, "generation_id": raw.get("id"), "response_model": raw.get("model"),
                "response_provider": raw.get("provider"), "usage": deepcopy(usage), "cost_usd": cost,
                "finish_reason": choices[0].get("finish_reason") if choices else None,
                "reasoning_returned": bool(message.get("reasoning") or message.get("reasoning_content")),
            })
            if self.spec.kind == "openrouter" and str(raw.get("provider", "")).casefold() != self.spec.provider.casefold():
                raise InfraError(f"provider pin failed: got {raw.get('provider')!r}, want {self.spec.provider!r}")
            if not choices:
                raise InfraError("response had no choices")
            return _assistant_message(message)
        raise InfraError(f"retries exhausted: {last}")


def _assistant_message(message: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only what is sent back on the next turn."""
    out: dict[str, Any] = {"role": "assistant", "content": message.get("content") or ""}
    calls = message.get("tool_calls") or []
    if calls:
        # A provider may omit fields; the setting then sees an unknown tool or bad
        # arguments and records an agent outcome instead of the run stopping.
        out["tool_calls"] = [
            {"id": c.get("id") or f"call_missing_id_{i}", "type": "function",
             "function": {"name": (c.get("function") or {}).get("name") or "",
                          "arguments": (c.get("function") or {}).get("arguments") or "{}"}}
            for i, c in enumerate(calls)
        ]
    # DeepSeek returns reasoning_content; it must not be sent back, so it is dropped here.
    return out


# --------------------------------------------------------------------------- ledger

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{number} is not an object")
            rows.append(value)
    return rows


def episode_id(setting: str, task_id: str, arm: str, model: str, rep: int = 0) -> str:
    if arm not in ALL_ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    return f"{setting}|{task_id}|{arm}|{model}|{rep}"


def _append_line(path: Path, line: str) -> None:
    """Append one JSONL row, starting a new line if the file does not end with one."""
    with path.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() > 0:
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) != b"\n":
                handle.write(b"\n")
        handle.write(line.encode("utf-8") + b"\n")
        handle.flush()


def _drop_truncated_tail(path: Path) -> str | None:
    """If the last line of a JSONL file does not parse (a crash mid-write), move it aside.

    Returns the dropped text, also saved to ``<name>.truncated``. Any other
    unparsable line still raises in ``read_jsonl``.
    """
    if not path.exists():
        return None
    data = path.read_text(encoding="utf-8")
    lines = data.split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return None
    try:
        json.loads(lines[-1])
        return None
    except json.JSONDecodeError:
        tail = lines.pop()
        (path.parent / (path.name + ".truncated")).open("a", encoding="utf-8").write(tail + "\n")
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return tail


class Ledger:
    """Append-only episode ledger plus an operations log, safe to resume.

    ``ledger.jsonl`` holds one row per completed episode (no duplicates: a
    second write of the same episode_id raises). ``operations.jsonl`` holds one
    row per attempt, including infrastructure failures and their cost.
    """

    def __init__(self, out_dir: Path):
        self.dir = out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = out_dir / "ledger.jsonl"
        self.ops_path = out_dir / "operations.jsonl"
        self._lock = threading.Lock()
        self.truncated_tail = _drop_truncated_tail(self.ledger_path)
        self.truncated_ops_tail = _drop_truncated_tail(self.ops_path)
        rows = read_jsonl(self.ledger_path)
        ids = [r["episode_id"] for r in rows]
        dup = [k for k, v in Counter(ids).items() if v > 1]
        if dup:
            raise ValueError(f"ledger already has duplicate episodes: {dup[:3]}")
        self.done = set(ids)
        self.spent = sum(float(r.get("episode_cost_usd", 0.0)) for r in read_jsonl(self.ops_path))

    def write_episode(self, row: Mapping[str, Any]) -> None:
        with self._lock:
            eid = row["episode_id"]
            if eid in self.done:
                raise ValueError(f"episode already in ledger: {eid}")
            _append_line(self.ledger_path, canonical(row))
            self.done.add(eid)

    def write_operation(self, row: Mapping[str, Any]) -> None:
        with self._lock:
            _append_line(self.ops_path, canonical(row))


def lock_run_dir(out_dir: Path) -> Any:
    """Hold an exclusive lock on ``out_dir/run.lock`` for this process's life; exit if another run holds it.

    Two runs appending to one ledger would both run the same episodes (2026-11-11). Keep the returned handle open.
    """
    import fcntl

    out_dir.mkdir(parents=True, exist_ok=True)
    handle = (out_dir / "run.lock").open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise SystemExit(f"another run is using {out_dir} (run.lock is held)")
    handle.seek(0)
    handle.truncate()
    handle.write(f"pid {os.getpid()} since {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n")
    handle.flush()
    return handle


class HarnessError(RuntimeError):
    """Raised by run_episodes when an episode failed with an exception that is not an InfraError."""


def run_episodes(jobs: list[Mapping[str, Any]], execute: Callable[[Mapping[str, Any]], dict[str, Any]],
                 ledger: Ledger, ceiling: CostCeiling, workers: int,
                 on_progress: Callable[[dict[str, Any]], None] | None = None,
                 requests_per_episode: int = 1, max_consecutive_infra: int = 5) -> dict[str, Any]:
    """Run jobs not yet in the ledger. ``execute`` returns the episode row or raises.

    Each job needs ``episode_id``; the model's calls append observations to
    ``job['_observations']`` so cost is counted even when the episode fails.

    - An ``InfraError`` is logged and the episode is not written (never scored).
    - Any other exception is a harness bug: no new episodes start, pending ones
      finish, and ``HarnessError`` is raised, so a bug that hits one arm cannot
      silently drop that arm's episodes.
    - After ``max_consecutive_infra`` InfraErrors in a row, no new episodes start
      (for example an empty account returning 402 on every call).
    - A new episode starts only if the ceiling has room for
      ``requests_per_episode`` worst-case requests, so episodes are not cut off
      mid-way by the ceiling.
    """
    todo = [j for j in jobs if j["episode_id"] not in ledger.done]
    written = failed = 0
    failed_by_arm: Counter = Counter()
    harness_errors: list[str] = []
    consecutive_infra = 0
    stopped: str | None = None
    started = time.monotonic()

    def wrapped(job: Mapping[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any], str | None]:
        observations: list[dict[str, Any]] = []
        job = dict(job, _observations=observations)
        kind = None
        try:
            row = execute(job)
            error = None
        except InfraError as exc:
            row, error, kind = None, f"{type(exc).__name__}: {str(exc)[:500]}", "infra"
        except Exception as exc:  # noqa: BLE001 - a harness bug; stops the run
            row, error, kind = None, f"{type(exc).__name__}: {str(exc)[:500]}", "harness"
        cost = sum(float(o.get("cost_usd", 0.0) or 0.0) for o in observations)
        op = {"episode_id": job["episode_id"], "arm": job.get("arm"), "completed": row is not None,
              "error": error, "error_kind": kind, "episode_cost_usd": cost,
              "requests": sum(1 for o in observations if "cost_usd" in o),
              "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        if row is not None:
            row.setdefault("episode_cost_usd", cost)
            row.setdefault("request_observations", observations)
        return row, op, kind

    def has_room() -> bool:
        with ceiling._lock:
            return ceiling.spent + ceiling.reserved + ceiling.worst * max(1, requests_per_episode) <= ceiling.ceiling

    pending: dict[Any, Mapping[str, Any]] = {}
    it = iter(todo)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def fill() -> None:
            while stopped is None and len(pending) < workers and has_room():
                try:
                    job = next(it)
                except StopIteration:
                    return
                pending[pool.submit(wrapped, job)] = job
        fill()
        interrupted = False
        while pending:
            try:
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            except KeyboardInterrupt:
                # 2026-11-11: the first Ctrl-C (or SIGTERM, if the caller maps it) starts no new episodes and lets
                # the running ones finish, so their rows and cost are written; a second one stops at once.
                if interrupted:
                    raise
                interrupted, stopped = True, "interrupted"
                print(f"interrupted: finishing {len(pending)} running episode(s); interrupt again to abort",
                      file=sys.stderr, flush=True)
                continue
            for future in finished:
                pending.pop(future)
                row, op, kind = future.result()
                ledger.write_operation(op)
                if row is not None:
                    ledger.write_episode(row)
                    written += 1
                    consecutive_infra = 0
                else:
                    failed += 1
                    failed_by_arm[op.get("arm")] += 1
                    if kind == "harness":
                        harness_errors.append(f"{op['episode_id']}: {op['error']}")
                        stopped = "harness_error"
                    else:
                        consecutive_infra += 1
                        if consecutive_infra >= max_consecutive_infra and stopped is None:
                            stopped = f"{consecutive_infra} infrastructure failures in a row"
                if on_progress:
                    on_progress({"written": written, "failed": failed, "cost_usd": ceiling.spent,
                                 "requests": ceiling.requests})
            fill()
    if stopped is None and len(todo) - written - failed > 0:
        stopped = "cost ceiling: no room to start the remaining episodes"
    summary = {"scheduled": len(todo), "written": written, "failed": failed,
               "failed_by_arm": dict(failed_by_arm), "not_started": len(todo) - written - failed,
               "stopped": stopped, "cost_usd": round(ceiling.spent, 4),
               "elapsed_s": round(time.monotonic() - started, 1)}
    if harness_errors:
        raise HarnessError(f"harness error(s), run stopped: {harness_errors[:3]}; summary {summary}")
    return summary


# --------------------------------------------------------------------------- analysis

def sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def _cluster_ci_values(pairs: list[tuple[str, float]], resamples: int = 2000, seed: int = 20261015) -> list[float] | None:
    return _cluster_ci(pairs, resamples, seed)  # same procedure; values may be fractional


def _cluster_ci(pairs: list[tuple[str, float]], resamples: int = 2000, seed: int = 20261015) -> list[float] | None:
    """95% percentile interval (points) of the mean paired difference, resampling tasks, not units.

    Repeats of one task are not independent; this keeps them together. The
    sign test reported next to it treats units as independent and is
    anti-conservative when there are repeats.
    """
    by_task: dict[str, list[int]] = defaultdict(list)
    for task, d in pairs:
        by_task[task].append(d)
    tasks = sorted(by_task)
    if len(tasks) < 2:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        pick = [rng.choice(tasks) for _ in tasks]
        vals = [d for t in pick for d in by_task[t]]
        means.append(sum(vals) / len(vals))
    means.sort()
    return [round(100 * means[int(0.025 * resamples)], 1), round(100 * means[int(0.975 * resamples) - 1], 1)]


def paired_summary(rows: list[Mapping[str, Any]], require_fault_fired: bool = False,
                   cluster_of: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Per model: pass counts per arm and paired comparisons on units complete in all base arms that were run.

    Rows need ``model``, ``task_id``, ``arm``, ``rep`` and ``passed``. The
    paired unit is (task_id, rep): repeat k of every arm is paired with repeat
    k of every other arm on the same task.

    Base arms are those of ``ARMS`` that appear in the model's rows (2026-10-16:
    a run may leave out ``warn_instruct`` or ``clean_2``); comparisons that need a
    missing arm are left out, and the pooled contrast needs all four. With all
    four base arms the output is as before. Late and optional arms are compared
    on the complete units that also have them. ``cluster_of`` maps a task id to a
    cluster id for the intervals (for example tasks sharing one faulted
    paragraph); by default each task is its own cluster.

    Three views (revised 2026-10-15 after search review round 1):

    - Primary (``*_vs_*``): every complete unit, no filter. Up to the first
      faulted result the arms are the same process, so this is an
      intention-to-treat comparison.
    - Exposed (``exposed``): units where every arm has ``exposed`` true. Each
      setting sets ``exposed`` in ALL arms by the same rule: the target result
      would have been served (in clean arms it is the true version). Units with
      any arm missing the field are left out of this view and counted.
    - Descriptive only (``fired_only``, when ``require_fault_fired``): drops
      units where the warn episode's fault did not fire. This filters warn
      arms only and is not a valid comparison; it is kept for description.
    """
    by_model: dict[str, dict[tuple[Any, str], Mapping[str, Any]]] = defaultdict(dict)
    for r in rows:
        key = ((r["task_id"], int(r.get("rep", 0))), r["arm"])
        if key in by_model[r["model"]]:
            raise ValueError(f"duplicate episode for {r['model']} {key}")
        by_model[r["model"]][key] = r
    out: dict[str, Any] = {}
    cl = (lambda t: cluster_of.get(t, t)) if cluster_of else (lambda t: t)
    for model, eps in sorted(by_model.items()):
        units = sorted({t for t, _ in eps})
        base = [a for a in ARMS if any(arm == a for _, arm in eps)]
        warn_base = [a for a in WARN_ARMS if a in base]
        complete = [t for t in units if all((t, a) in eps for a in base)]
        exposed = [t for t in complete if all(eps[(t, a)].get("exposed") is True for a in base)]
        no_flag = [t for t in complete if any("exposed" not in eps[(t, a)] for a in base)]
        exposed_set = set(exposed)

        def compare(us: list, a: str, b: str, need_fire: bool = False) -> dict[str, Any]:
            ts = [t for t in us if not need_fire or eps[(t, b)].get("fault_fired")]
            wins = sum(1 for t in ts if eps[(t, b)]["passed"] and not eps[(t, a)]["passed"])
            losses = sum(1 for t in ts if eps[(t, a)]["passed"] and not eps[(t, b)]["passed"])
            n = len(ts)
            return {"n": n, "wins": wins, "losses": losses,
                    "diff_points": round(100 * (wins - losses) / n, 1) if n else None,
                    "sign_p": sign_test_p(wins, losses),
                    "ci95_task_cluster": _cluster_ci([(cl(t[0]), int(bool(eps[(t, b)]["passed"])) - int(bool(eps[(t, a)]["passed"])))
                                                      for t in ts])}

        def pooled(us: list) -> dict[str, Any]:
            # Pre-specified pooled contrast: per unit, mean of the two warn arms
            # minus mean of the two clean arms (each in {-1, -0.5, 0, 0.5, 1}).
            diffs = [((int(bool(eps[(t, "warn_plain")]["passed"])) + int(bool(eps[(t, "warn_instruct")]["passed"])))
                      - (int(bool(eps[(t, "clean_1")]["passed"])) + int(bool(eps[(t, "clean_2")]["passed"])))) / 2
                     for t in us]
            n = len(diffs)
            pos, neg = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
            return {"n": n, "mean_diff_points": round(100 * sum(diffs) / n, 1) if n else None,
                    "units_warn_better": pos, "units_clean_better": neg, "sign_p": sign_test_p(pos, neg),
                    "ci95_task_cluster": _cluster_ci_values([(cl(t[0]), d) for t, d in zip(us, diffs)])}

        def view(us: list, need_fire: bool = False) -> dict[str, Any]:
            v: dict[str, Any] = {"units": len(us), "pass": {a: sum(bool(eps[(t, a)]["passed"]) for t in us) for a in base}}
            if "clean_1" in base and "clean_2" in base:
                v["clean_2_vs_clean_1"] = compare(us, "clean_1", "clean_2")
            for w in warn_base:
                for c in ("clean_1", "clean_2"):
                    if c in base:
                        v[f"{w}_vs_{c}"] = compare(us, c, w, need_fire)
            if len(warn_base) == 2:
                v["warn_instruct_vs_warn_plain"] = compare(us, "warn_plain", "warn_instruct")
            if len(base) == len(ARMS):
                v["pooled_warn_vs_pooled_clean"] = pooled(us)
            v["fault_fired"] = {w: sum(bool(eps[(t, w)].get("fault_fired")) for t in us) for w in warn_base}
            return v

        res: dict[str, Any] = {"units_seen": len(units), "units_complete": len(complete), "base_arms": base}
        res.update(view(complete))
        for extra in OPTIONAL_ARMS + tuple(LATE_ARMS) + CONTROL_ARMS:
            with_extra = [t for t in complete if (t, extra) in eps]
            if with_extra:
                block: dict[str, Any] = {"units": len(with_extra),
                                         "pass": sum(bool(eps[(t, extra)]["passed"]) for t in with_extra)}
                for c in ("clean_1", "clean_2"):
                    if c in base:
                        block[f"{extra}_vs_{c}"] = compare(with_extra, c, extra)
                if "warn_plain" in base:
                    block[f"warn_plain_vs_{extra}"] = compare(with_extra, extra, "warn_plain")
                    block[f"{extra}_vs_warn_plain"] = compare(with_extra, "warn_plain", extra)
                if extra == "warn_late2":
                    both = [t for t in with_extra if (t, "warn_late1") in eps]
                    if both:
                        block["warn_late2_vs_warn_late1"] = compare(both, "warn_late1", "warn_late2")
                ex = [t for t in with_extra if t in exposed_set and eps[(t, extra)].get("exposed") is True]
                block["exposed"] = {f"{extra}_vs_{c}": compare(ex, c, extra) for c in ("clean_1", "clean_2") if c in base}
                res[extra] = block
        res["exposed"] = view(exposed)
        res["exposed"]["units_without_flag"] = len(no_flag)
        if require_fault_fired:
            res["fired_only"] = view(complete, need_fire=True)
        out[model] = res
    return out


def make_jobs(setting: str, task_ids: Iterable[str], models: Iterable[str], seed: int,
              arms: Iterable[str] = ARMS, rep: int = 0) -> list[dict[str, Any]]:
    jobs = [{"episode_id": episode_id(setting, t, a, m, rep), "setting": setting, "task_id": t, "arm": a,
             "model": m, "rep": rep} for t in task_ids for a in arms for m in models]
    random.Random(seed).shuffle(jobs)  # interleave arms so drift over time hits all arms alike
    return jobs


def wandb_run(setting: str, model: str, config: Mapping[str, Any], group: str):
    if not os.environ.get("WANDB_API_KEY"):
        raise InfraError("WANDB_API_KEY is not set")
    import wandb

    return wandb.init(project="recovery-gap", group=group, job_type=setting,
                      name=f"{setting}-{model}-{datetime.now(timezone.utc):%Y%m%d-%H%M}",
                      config=dict(config), mode="online")
