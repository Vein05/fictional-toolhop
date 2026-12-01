"""Scoring for the ToolHop setting.

Primary score: ToolHop's released rule (``code/evaluation_closed.py``,
``sample_process``) applied to the agent's final answer:

- take the text inside ``<answer>...</answer>`` if present;
- if the gold answer evaluates as a Python value, the answer must evaluate to an
  equal value (so the numeric gold ``4`` needs the answer ``4`` or ``4.0``);
- otherwise the gold, lowercased and without a trailing ``.0``, must be a
  substring of the answer lowercased, without a trailing ``.0`` and with commas
  removed.

Two deliberate differences from the released code, both documented in
``spec/toolhop_design.md``:

- the released code calls ``eval`` on the gold and on the model's answer. We
  never ``eval`` text: ``safe_eval`` accepts Python literals and plain
  arithmetic on numbers, which covers every gold in the dataset that ``eval``
  turns into a value (checked in the tests); a name such as ``Paris`` raises,
  as it does in the released code;
- the released code also counts an episode correct when the tool message just
  before the final answer contains the gold. That clause depends on the route,
  so it is not in the primary score; it is logged as ``released_tool_credit``.

Secondary score: exact match after ``normalize`` (case, whitespace, commas, a
trailing ``.0`` and end punctuation removed; numbers compared by value).
"""

from __future__ import annotations

import ast
import operator
import re
from typing import Any

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


class NotEvaluable(ValueError):
    pass


def safe_eval(text: str) -> Any:
    """Value of ``text`` if it is a Python literal or arithmetic on number literals; else NotEvaluable."""
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except (SyntaxError, ValueError) as exc:
        raise NotEvaluable(str(exc)) from exc

    def ev(node: ast.AST) -> Any:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, complex, str, bytes, bool, type(None))):
            return node.value
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            vals = [ev(e) for e in node.elts]
            return list(vals) if isinstance(node, ast.List) else tuple(vals) if isinstance(node, ast.Tuple) else set(vals)
        if isinstance(node, ast.Dict):
            return {ev(k): ev(v) for k, v in zip(node.keys, node.values) if k is not None}
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (left, right)):
                raise NotEvaluable("arithmetic on non-numbers")
            if isinstance(node.op, ast.Pow) and abs(right) > 64:
                raise NotEvaluable("power too large")
            try:
                return _OPS[type(node.op)](left, right)
            except (ZeroDivisionError, OverflowError) as exc:
                raise NotEvaluable(str(exc)) from exc
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            v = ev(node.operand)
            if not isinstance(v, (int, float)):
                raise NotEvaluable("unary on non-number")
            return _UNARY[type(node.op)](v)
        raise NotEvaluable(type(node).__name__)

    try:
        return ev(tree.body)
    except (TypeError, RecursionError) as exc:
        raise NotEvaluable(str(exc)) from exc


def extract_answer(text: str) -> str:
    s = text or ""
    if "<answer>" in s:
        s = s.split("<answer>")[-1]
        if "</answer>" in s:
            s = s.split("</answer>")[0]
    return s


def released_correct(answer_text: str, gold: str) -> bool:
    """ToolHop's released answer rule on the final answer (without the tool-message clause)."""
    if not (answer_text or "").strip():
        return False
    solution = extract_answer(answer_text)
    try:
        truth = safe_eval(gold.strip())
    except NotEvaluable:
        return str(gold).removesuffix(".0").lower() in str(solution).removesuffix(".0").replace(",", "").lower()
    try:
        return safe_eval(solution.strip()) == truth
    except NotEvaluable:
        return False


def released_tool_credit(last_tool_content: str | None, gold: str) -> bool:
    """The released clause that credits a gold found in the tool message just before the final answer."""
    if last_tool_content is None:
        return False
    return gold.removesuffix(".0").lower() in last_tool_content.removesuffix(".0").replace(",", "").lower()


def normalize(s: str) -> str:
    s = extract_answer(s or "").strip().lower().replace(",", "")
    s = re.sub(r"\s+", " ", s).strip(" .'\"`")
    return s.removesuffix(".0")


def exact_match(answer_text: str, gold: str) -> bool:
    a, g = normalize(answer_text), normalize(gold)
    if not a:
        return False
    try:
        return float(a) == float(g)
    except ValueError:
        return a == g


def score(answer_text: str, gold: str, wrong_final: str | None = None) -> dict[str, Any]:
    out = {"passed": released_correct(answer_text, gold), "exact_match": exact_match(answer_text, gold)}
    if wrong_final is not None:
        out["answered_wrong_final"] = released_correct(answer_text, wrong_final) and not out["passed"]
    return out
