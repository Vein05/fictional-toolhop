"""Run ToolHop tool functions in a separate sandboxed process.

Each ``run_calls`` starts one fresh ``python3 -I -B`` worker (``_worker.py``),
sends it the calls and waits with a timeout. In an episode every tool call gets
its own worker, so no state can pass between calls or episodes. On macOS the
worker runs under ``sandbox-exec`` with network and file writes denied; on
other systems the worker's own guards apply (blocked sockets, RLIMIT_FSIZE 0,
CPU limit, restricted builtins and imports) and ``SANDBOX_KIND`` says so.

A worker that cannot start or returns garbage is an infrastructure failure
(``common.InfraError``); a tool that raises or times out is the tool's output,
as in ToolHop's released harness.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from recgap.settings import common
from recgap.settings.toolhop import screen

WORKER = Path(__file__).with_name("_worker.py")
SCREEN = Path(__file__).with_name("screen.py")
TOOL_TIMEOUT_S = 10  # ToolHop's released harness: func_set_timeout(10)
_PROFILE = '(version 1)(allow default)(deny network*)(deny file-write*)(allow file-write* (literal "/dev/null"))'
_SANDBOX_EXEC = shutil.which("sandbox-exec") if sys.platform == "darwin" else None
SANDBOX_KIND = "sandbox-exec(no network, no file writes)+worker guards" if _SANDBOX_EXEC else "worker guards only"


def _command() -> list[str]:
    cmd = [sys.executable, "-I", "-B", str(WORKER)]
    if _SANDBOX_EXEC:
        cmd = [_SANDBOX_EXEC, "-p", _PROFILE] + cmd
    return cmd


def run_calls(calls: Sequence[Mapping[str, Any]], timeout_s: int = TOOL_TIMEOUT_S) -> list[dict[str, Any]]:
    """Run ``[{"source", "func", "kwargs"}]`` in one fresh worker; return one result per call.

    Sources are screened here first; a rejected source is never sent.
    """
    out: list[dict[str, Any] | None] = [None] * len(calls)
    send = []
    for i, c in enumerate(calls):
        reason = screen.screen_source(c["source"], c["func"])
        if reason is not None:
            out[i] = {"status": "rejected", "content": f"an error occured when call {c['func']}: {reason}",
                      "value": None, "stdout": ""}
        else:
            send.append((i, {"source": c["source"], "func": c["func"], "kwargs": c.get("kwargs")}))
    if send:
        req = {"screen_path": str(SCREEN), "timeout_s": timeout_s, "calls": [c for _, c in send]}
        wall = timeout_s * len(send) + 20
        try:
            proc = subprocess.run(_command(), input=json.dumps(req, ensure_ascii=False), capture_output=True,
                                  text=True, timeout=wall, cwd=str(WORKER.parent))
        except subprocess.TimeoutExpired as exc:
            if len(send) == 1:  # the worker hung past its own alarm: still the tool's behaviour
                i, c = send[0]
                out[i] = {"status": "error", "content": f"an error occured when call {c['func']}: timed out",
                          "value": None, "stdout": ""}
                return out  # type: ignore[return-value]
            raise common.InfraError(f"tool sandbox batch timed out after {wall}s") from exc
        except OSError as exc:
            raise common.InfraError(f"tool sandbox failed to start: {exc}") from exc
        try:
            results = json.loads(proc.stdout.strip().splitlines()[-1])["results"]
        except (ValueError, IndexError, KeyError) as exc:
            if len(send) == 1 and proc.returncode not in (0, None) and proc.returncode < 0:
                # killed by a signal (CPU limit): the tool's behaviour, as a timeout would be
                i, c = send[0]
                out[i] = {"status": "error", "content": f"an error occured when call {c['func']}: timed out",
                          "value": None, "stdout": ""}
                return out  # type: ignore[return-value]
            raise common.InfraError(f"tool sandbox returned no result (code {proc.returncode}): "
                                    f"{proc.stderr.strip()[-300:]}") from exc
        if len(results) != len(send):
            raise common.InfraError("tool sandbox returned the wrong number of results")
        for (i, _), r in zip(send, results):
            out[i] = r
    return out  # type: ignore[return-value]


def run_call(source: str, func: str, kwargs: Any, timeout_s: int = TOOL_TIMEOUT_S) -> dict[str, Any]:
    return run_calls([{"source": source, "func": func, "kwargs": kwargs}], timeout_s)[0]
