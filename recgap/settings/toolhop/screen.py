"""Static screen for ToolHop's dataset-supplied tool code.

The ``functions`` field of every ToolHop example is Python source written by the
dataset authors' pipeline. It is executed only in a separate sandboxed process
(``sandbox.py``), and only after it passes this screen. The screen is
deliberately strict; a task with any rejected tool is dropped.

Rules (a function is rejected on the first that fails):

- it parses, and defines a function with the tool's name at module level;
- imports only modules in ``ALLOWED_IMPORTS`` (standard library, no file,
  process or network access), no relative imports, no ``import *``;
- no attribute access to a dunder name or to a name in ``BANNED_NAMES``;
- no use of a dunder name other than ``__name__``, and no use of a name in
  ``BANNED_NAMES`` (``input`` is allowed: 2,600 tools use it as a parameter
  name, and the sandbox gives no ``input`` builtin);
- no string constant containing ``__`` (closes ``"{0.__class__}".format(x)``).

This module only parses; it never executes the code. It is imported by the
sandbox worker too, which re-checks before executing.
"""

from __future__ import annotations

import ast
import warnings

ALLOWED_IMPORTS = frozenset({
    "re", "math", "cmath", "datetime", "json", "string", "collections", "calendar", "itertools",
    "functools", "statistics", "fractions", "decimal", "numbers", "unicodedata", "typing",
})

BANNED_NAMES = frozenset({
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr",
    "delattr", "breakpoint", "help", "exit", "quit", "memoryview", "os", "sys", "subprocess", "socket",
    "builtins", "importlib", "shutil", "pathlib", "ctypes", "signal", "threading", "multiprocessing",
    "pickle", "marshal", "system", "popen", "spawn", "fork", "rmtree", "urlopen",
    "loader", "load_module", "f_globals", "f_locals", "gi_frame", "cr_frame", "tb_frame",
})


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def screen_source(source: str, func_name: str) -> str | None:
    """Return None if the source passes, else a short reason."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)  # e.g. "\d" in a non-raw string
            tree = ast.parse(source)
    except SyntaxError as exc:
        return f"syntax_error: {exc.msg}"
    defs = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if func_name not in defs:
        return "tool_function_not_defined"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    return f"import_not_allowed: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                return "relative_import"
            if (node.module or "") not in ALLOWED_IMPORTS:
                return f"import_not_allowed: {node.module}"
            for alias in node.names:
                if alias.name == "*":
                    return "import_star"
                if alias.name in BANNED_NAMES or _is_dunder(alias.name):
                    return f"banned_import_name: {alias.name}"
        elif isinstance(node, ast.Attribute):
            if _is_dunder(node.attr) or node.attr.startswith("__") or node.attr in BANNED_NAMES:
                return f"banned_attribute: {node.attr}"
        elif isinstance(node, ast.Name):
            if node.id in BANNED_NAMES or (_is_dunder(node.id) and node.id != "__name__"):
                return f"banned_name: {node.id}"
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in BANNED_NAMES or _is_dunder(node.name):
                return f"banned_definition: {node.name}"
        elif isinstance(node, ast.arg):
            if node.arg in BANNED_NAMES or _is_dunder(node.arg):
                return f"banned_argument_name: {node.arg}"
        elif isinstance(node, ast.keyword):
            if node.arg and (node.arg in BANNED_NAMES or _is_dunder(node.arg)):
                return f"banned_keyword: {node.arg}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            text = node.value if isinstance(node.value, str) else node.value.decode("latin-1")
            if "__" in text:
                return "string_with_double_underscore"
        elif isinstance(node, (ast.AsyncFunctionDef, ast.Await, ast.AsyncFor, ast.AsyncWith)):
            return "async_code"
    return None
