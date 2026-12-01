"""Sandbox worker: runs ToolHop tool functions. Started by ``sandbox.py`` as ``python3 -I -B <this file>``.

Reads one JSON request on stdin::

    {"screen_path": ".../screen.py", "timeout_s": 10,
     "calls": [{"source": "...", "func": "name", "kwargs": {...}}, ...]}

and writes one JSON line on stdout: ``{"results": [{"status", "content", "value", "stdout"}, ...]}``.

``content`` is what ToolHop's released harness (``code/evaluation_closed.py``,
``get_feedback``) puts in the tool message: ``json.dumps(result,
ensure_ascii=False)``, or ``"an error occured when call <name>: <error>"`` when
the call raises, times out or returns something JSON cannot encode. Every call
runs on fresh globals with a restricted set of builtins and an import hook that
admits only the screen's allowlist. Before any tool code runs, the worker
blocks sockets, forbids writing files (RLIMIT_FSIZE 0) and caps CPU time. On
macOS the parent also wraps this process in ``sandbox-exec`` with network and
file writes denied.
"""

import builtins
import importlib.util
import io
import json
import resource
import signal
import socket
import sys
from contextlib import redirect_stderr, redirect_stdout

SAFE_BUILTINS = (
    "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes", "callable", "chr", "complex", "dict",
    "divmod", "enumerate", "filter", "float", "format", "frozenset", "hasattr", "hash", "hex", "id", "int",
    "isinstance", "issubclass", "iter", "len", "list", "map", "max", "min", "next", "object", "oct", "ord", "pow",
    "print", "range", "repr", "reversed", "round", "set", "slice", "sorted", "staticmethod", "classmethod",
    "property", "str", "sum", "super", "tuple", "type", "zip", "__build_class__",
    "BaseException", "Exception", "ArithmeticError", "AssertionError", "AttributeError", "IndexError", "KeyError",
    "LookupError", "NameError", "NotImplementedError", "OverflowError", "RuntimeError", "StopIteration",
    "TypeError", "ValueError", "ZeroDivisionError", "UnicodeError", "UnicodeDecodeError", "UnicodeEncodeError",
    "NotImplemented", "Ellipsis", "True", "False", "None",
)


class ToolTimeout(Exception):
    pass


def _alarm(signum, frame):  # noqa: ARG001
    raise ToolTimeout("timed out")


def _blocked(*args, **kwargs):  # noqa: ARG001
    raise PermissionError("network access is disabled in the tool sandbox")


def main() -> None:
    req = json.loads(sys.stdin.read())
    spec = importlib.util.spec_from_file_location("toolhop_screen", req["screen_path"])
    screen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(screen)
    allowed = screen.ALLOWED_IMPORTS
    modules = {name: importlib.import_module(name) for name in sorted(allowed)}
    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
        if level or name not in allowed:
            raise ImportError(f"import of {name!r} is not allowed in the tool sandbox")
        return real_import(name, globals, locals, fromlist, level)

    safe = {k: getattr(builtins, k) for k in SAFE_BUILTINS if hasattr(builtins, k)}
    safe["__import__"] = guarded_import

    timeout = int(req.get("timeout_s", 10))
    calls = req["calls"]
    for mod in (socket,):
        mod.socket = _blocked
        mod.create_connection = _blocked
        mod.getaddrinfo = _blocked
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        cpu = timeout * max(1, len(calls)) + 5
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    except (ValueError, OSError):
        pass
    signal.signal(signal.SIGALRM, _alarm)
    del modules
    results = []
    for call in calls:
        func, source, kwargs = call["func"], call["source"], call.get("kwargs")
        out = io.StringIO()
        status, content, value = "ok", "", None
        reason = screen.screen_source(source, func)
        if reason is not None:
            results.append({"status": "rejected", "content": f"an error occured when call {func}: {reason}",
                            "value": None, "stdout": ""})
            continue
        signal.alarm(timeout)
        try:
            with redirect_stdout(out), redirect_stderr(out):
                g = {"__builtins__": dict(safe), "__name__": "toolhop_tool"}
                exec(compile(source, f"<tool {func}>", "exec"), g)  # noqa: S102 - screened, sandboxed
                if not isinstance(kwargs, dict):
                    raise TypeError(f"{func}() argument after ** must be a mapping, not {type(kwargs).__name__}")
                result = g[func](**kwargs)
                content = json.dumps(result, ensure_ascii=False)
                value = json.loads(content)
        except ToolTimeout as exc:
            status, content = "error", f"an error occured when call {func}: {exc}"
        except Exception as exc:  # noqa: BLE001 - any tool failure is the tool's output
            status, content = "error", f"an error occured when call {func}: {exc}"
        finally:
            signal.alarm(0)
        results.append({"status": status, "content": content, "value": value, "stdout": out.getvalue()[:2000]})
    sys.stdout.write(json.dumps({"results": results}, ensure_ascii=False) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
