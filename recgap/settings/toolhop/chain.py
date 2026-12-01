"""Offline task preparation for ToolHop: reference chain, fault plan, shadow chain, silence check.

No model calls. Every tool execution goes through ``sandbox.run_calls``.

Words used here:

- hop j: the j-th sub-question of a ToolHop example, with its own tool and answer a_j.
- reference call R_j: arguments for hop j's tool, found by search, whose output
  contains a_j. It stands in for what a correct agent would call.
- faulted hop k: the hop whose tool returns a wrong value w_k (hop 1 whenever
  two or more later hops depend on it, else the earliest hop that has two or
  more dependent later hops including the last).
- shadow chain: in fault arms, the tools after hop k behave as if the world
  were consistent with w_k. A "compute" tool (one whose output depends on its
  input, for example counting letters) simply runs on the wrong input. A
  "lookup" tool (a table keyed on exact inputs, which would answer 'Unknown'
  for the wrong input) is answered by running it on the true input and
  relabelling true values to wrong ones in its output. The relabelling map
  pairs every true hop value that the wrong chain changes with its wrong value.
"""

from __future__ import annotations

import ast
import datetime as dt
import hashlib
import itertools
import json
import random
import re
import warnings
from typing import Any, Iterable, Mapping, Sequence

from recgap.settings.toolhop import sandbox

MAX_COMBOS_REQUIRED = 60
MAX_COMBOS_OPTIONAL = 240
JUNK = ("Zzqx Unlisted Entry", "Q")
JUNK_NUM = (987654, 3)
TOP_SIMILAR = 25

# --------------------------------------------------------------------------- text helpers


def norm(s: Any) -> str:
    """Lowercase, commas removed (as ToolHop's released scorer does to the answer), whitespace collapsed."""
    s = str(s).lower().replace(",", " ")
    return re.sub(r"\s+", " ", s).strip()


def canon(s: Any) -> str:
    """Canonical form for matching an argument string: casefold, collapse whitespace, strip quotes and end punctuation."""
    s = re.sub(r"\s+", " ", str(s).casefold()).strip()
    return s.strip(" '\"`.;:")


_NUM = re.compile(r"^-?\d+(\.\d+)?$")


def as_number(s: Any) -> float | None:
    t = str(s).strip()
    if _NUM.match(t):
        return float(t)
    return None


def contains(hay: Any, needle: Any) -> bool:
    """Word-bounded containment after ``norm``; numbers compare by value against number tokens."""
    h, n = norm(hay), norm(needle)
    if not n:
        return False
    num = as_number(needle)
    if num is not None:
        return any(float(x) == num for x in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w])", str(hay).replace(",", "")))
    return re.search(r"(?<![a-z0-9])" + re.escape(n) + r"(?![a-z0-9])", h) is not None


MISS = re.compile(r"\bunknown\b|not found|no (?:information|data|record|result|match)|not available|unavailable|"
                  r"an error occured|\berror\b|\binvalid\b|could not|cannot find|no .{0,30} found|"
                  # fallbacks some lookup tools print for an unknown input (2026-10-16): with lookups required to
                  # miss on the wrong input, these were served as compute output ("Simulated data for The Prince and Me")
                  r"\bsimulated (?:result|data)\b|^\W*simulated\W*$|genealogical information for", re.I)


def looks_like_miss(content: str) -> bool:
    c = content.strip()
    return bool(MISS.search(c)) or c in ("", "null", "[]", "{}", '""', "None")


# --------------------------------------------------------------------------- parsing the example


def func_name(source: str) -> str:
    return source.split("def", 1)[1].split("(", 1)[0].strip()


def body_constants(source: str, name: str) -> list[str]:
    """String constants inside the tool function's body (not module-level example calls)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(source)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    out: list[str] = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and 2 <= len(node.value) <= 80:
            if node.value not in out:
                out.append(node.value)
    return out


def core(value: str) -> str:
    """Value without a trailing qualifier: 'Stanley Park, Blackpool' -> 'Stanley Park', 'Sing (2016 film)' -> 'Sing'."""
    v = re.sub(r"\s*\([^)]*\)\s*$", "", value).strip()
    if "," in v and not re.search(r"\d", v.split(",", 1)[1]):
        v = v.split(",", 1)[0].strip()
    return v or value


def qualifier(value: str) -> str:
    c = core(value)
    return value[len(c):] if value.startswith(c) else ""


def forms(value: str) -> list[str]:
    out = [value]
    c = core(value)
    if c != value and len(c) >= 2:
        out.append(c)
    return out


# --------------------------------------------------------------------------- reference chain search


def _schema_type(p: Mapping[str, Any]) -> str:
    t = p.get("type", "string")
    if isinstance(t, list):
        t = t[0] if t else "string"
    return str(t)


def _numbers_in(*texts: str) -> list[Any]:
    out: list[Any] = []
    for t in texts:
        for m in re.findall(r"-?\d+(?:\.\d+)?", str(t)):
            v: Any = float(m) if "." in m else int(m)
            if v not in out:
                out.append(v)
    return out


def _string_candidates(q: str, consts: list[str], prior: list[str]) -> list[str]:
    ql = q.casefold()
    from_body = sorted([c for c in consts if c.casefold() in ql and len(c.strip()) >= 2], key=lambda c: -len(c))
    from_prior: list[str] = []
    for a in reversed(prior):
        for f in forms(a):
            if f not in from_prior:
                from_prior.append(f)
    in_q = [f for f in from_prior if f.casefold() in ql]
    rest = [f for f in from_prior if f not in in_q]
    out: list[str] = []
    for c in in_q + from_body + rest:
        if c not in out:
            out.append(c)
    return out[:6]


def _param_candidates(name: str, p: Mapping[str, Any], q: str, consts: list[str], prior: list[str]) -> list[Any]:
    t = _schema_type(p)
    if "enum" in p:
        return list(p["enum"])[:8]
    if t == "string":
        return _string_candidates(q, consts, prior)
    if t in ("integer", "number"):
        nums = _numbers_in(q, *prior[-2:])
        return [int(x) if t == "integer" and float(x).is_integer() else x for x in nums][:5]
    if t == "array":
        items = p.get("items", {}) if isinstance(p.get("items"), dict) else {}
        it = _schema_type(items) if items else "string"
        if "enum" in items:
            return [[e] for e in items["enum"]][:8]
        if it in ("integer", "number"):
            nums = _numbers_in(q, *prior[-1:])
            return [nums] if nums else []
        strs = _string_candidates(q, consts, prior)
        out: list[Any] = [[s] for s in strs[:5]]
        if len(strs) >= 2:
            out.append(strs[:2])
        return out
    if t == "boolean":
        return [True, False]
    return []


def _optional_variants(props: Mapping[str, Any], required: Sequence[str], q: str = "") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for name, p in props.items():
        if name in required or not isinstance(p, dict):
            continue
        t = _schema_type(p)
        if t == "integer" and "enum" not in p:
            out += [{name: n} for n in _numbers_in(q) if isinstance(n, int)][:3]
        elif "enum" in p:
            out += [{name: e} for e in p["enum"][:8]]
        elif t == "array" and isinstance(p.get("items"), dict) and "enum" in p["items"]:
            enum = p["items"]["enum"][:6]
            out += [{name: [e]} for e in enum]
            out += [{name: list(c)} for c in itertools.combinations(enum, 2)]
        elif t == "boolean":
            out += [{name: True}, {name: False}]
    return out


def example_calls(source: str, name: str) -> list[dict[str, Any]]:
    """Keyword arguments of example calls to the tool written in its source (module-level code or comments).

    Many ToolHop tool sources end with an example such as ``# result = f(film_title='Jack', year=2015)``.
    Only literal arguments are kept; positional ones are mapped to the function's parameter names.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(source)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    params = [a.arg for a in fn.args.args]
    trees = [n for n in tree.body if n is not fn]
    for line in source.splitlines():
        t = line.strip()
        if t.startswith("#") and name + "(" in t:
            t = t.lstrip("#").strip()
            t = t.split("#", 1)[0] if t.count("#") else t
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    trees.append(ast.parse(t))
            except SyntaxError:
                continue
    out: list[dict[str, Any]] = []
    for node in (n for t in trees for n in ast.walk(t)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name:
            try:
                kw = {params[i]: ast.literal_eval(a) for i, a in enumerate(node.args)}
                kw.update({k.arg: ast.literal_eval(k.value) for k in node.keywords if k.arg})
            except (ValueError, IndexError, TypeError, SyntaxError, RecursionError):
                continue
            if kw not in out:
                out.append(kw)
    return out


def output_has_answer(content: str, answer: str) -> bool:
    return any(contains(content, f) for f in forms(answer))


def solve_hop(source: str, schema: Mapping[str, Any], q: str, answer: str, prior: list[str]) -> dict[str, Any] | None:
    """Search for a call of this hop's tool whose output contains the hop's answer. Returns the first found.

    Order: example calls written in the tool's source; then combinations of candidate values for the required
    parameters (strings from the sub-question, earlier answers and the tool's own constants; numbers from the
    sub-question); then those combinations with one optional parameter added.
    """
    name = schema["name"]
    params = schema.get("parameters", {}) or {}
    props = params.get("properties", {}) or {}
    required = [r for r in params.get("required", []) or [] if r in props]
    consts = body_constants(source, name)
    cands = [_param_candidates(r, props[r], q, consts, prior) for r in required]
    base = [dict(zip(required, combo)) for combo in itertools.islice(itertools.product(*cands), MAX_COMBOS_REQUIRED)]
    if not base and not required:
        base = [{}]
    wide = []
    if base or not required:
        wide = [dict(b, **o) for b in base[:4] for o in _optional_variants(props, required, q)][:MAX_COMBOS_OPTIONAL]
    for batch in (example_calls(source, name), base, wide):
        if not batch:
            continue
        res = sandbox.run_calls([{"source": source, "func": name, "kwargs": kw} for kw in batch])
        for kw, r in zip(batch, res):
            if r["status"] == "ok" and output_has_answer(r["content"], answer):
                return {"args": kw, "content": r["content"], "value": r["value"]}
    return None


# --------------------------------------------------------------------------- dependency


def _leaves(value: Any) -> Iterable[Any]:
    if isinstance(value, dict):
        for v in value.values():
            yield from _leaves(v)
    elif isinstance(value, list):
        for v in value:
            yield from _leaves(v)
    else:
        yield value


def depends(args: Mapping[str, Any], answer: str) -> bool:
    """True if some argument leaf is (a form of) the answer, or contains it as a word sequence."""
    for leaf in _leaves(args):
        if isinstance(leaf, bool):
            continue
        for f in forms(answer):
            num = as_number(f)
            if num is not None and isinstance(leaf, (int, float)) and float(leaf) == num:
                return True
            if isinstance(leaf, str) and (canon(leaf) == canon(f) or (len(f) >= 3 and contains(leaf, f))):
                return True
    return False


def dependents(hops: Sequence[Mapping[str, Any]], k: int) -> list[int]:
    """Hops after k that depend on k directly or through other hops (0-based indices)."""
    dep = {k}
    for j in range(k + 1, len(hops)):
        if any(depends(hops[j]["ref_args"], hops[i]["answer"]) for i in dep):
            dep.add(j)
    return sorted(dep - {k})


# --------------------------------------------------------------------------- relabelling


def _pattern(keys: Sequence[str], flags: int = 0) -> re.Pattern[str]:
    alts = sorted(set(keys), key=lambda s: -len(s))
    return re.compile("(?<![A-Za-z0-9])(" + "|".join(re.escape(a) for a in alts) + ")(?![A-Za-z0-9])", flags)


def same_casing(template: str, occurrence: str, target: str) -> str:
    """``target`` written in the casing pattern by which ``occurrence`` differs from ``template``."""
    if occurrence == template:
        return target
    if occurrence == template.lower():
        return target.lower()
    if occurrence == template.upper():
        return target.upper()
    if occurrence == template.title():
        return target.title()
    return target


def relabel(value: Any, pairs: Sequence[tuple[str, str]], case_insensitive: bool = False) -> Any:
    """Replace each ``a`` by ``b`` for (a, b) in pairs, in one pass over every string leaf and string dict key.

    Dict keys are relabelled since 2026-10-16: a tool keyed by person (``{"Khyentse Norbu": {...}}``) showed the
    true name on the faulted path (review round 2).

    Matches are word-bounded. With ``case_insensitive``, an occurrence of ``a`` in another casing (all lower,
    all upper, title case) is replaced by ``b`` in that same casing, so a tool that accepts only one casing of
    the true value accepts only the same casing of the wrong one. Numeric leaves equal to a numeric ``a``
    become the numeric ``b``.
    """
    pairs = [(a, b) for a, b in pairs if a and a != b]
    if not pairs:
        return value
    table = {a: b for a, b in pairs}
    ci = {a.casefold(): (a, b) for a, b in reversed(pairs)}
    pat = _pattern(list(table), re.I if case_insensitive else 0)
    nums = {as_number(a): b for a, b in pairs if as_number(a) is not None and as_number(b) is not None}

    def sub(m: re.Match[str]) -> str:
        occ = m.group(1)
        if occ in table:
            return table[occ]
        a, b = ci.get(occ.casefold(), (occ, occ))
        return same_casing(a, occ, b)

    def one(v: Any) -> Any:
        if isinstance(v, dict):
            return {(pat.sub(sub, k) if isinstance(k, str) else k): one(x) for k, x in v.items()}
        if isinstance(v, list):
            return [one(x) for x in v]
        if isinstance(v, bool) or v is None:
            return v
        if isinstance(v, (int, float)):
            if float(v) in nums:
                f = float(nums[float(v)])
                return int(f) if isinstance(v, int) and f.is_integer() else f
            return v
        if isinstance(v, str):
            return pat.sub(sub, v)
        return v

    return one(value)


def content_of(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


# --------------------------------------------------------------------------- wrong values


_PERSON_Q = re.compile(r"\b(who|whom|whose)\b", re.I)
_DATE_FORMATS = ("%d %B %Y", "%B %d, %Y", "%Y-%m-%d", "%Y-%m-%d %H:%M", "%B %Y")


def value_kind(answer: str, question: str) -> str:
    a = answer.strip()
    if re.fullmatch(r"-?\d+", a):
        n = int(a)
        return "year" if 1000 <= n <= 2100 and re.search(r"\b(year|when|born|died|founded|released|published)\b", question, re.I) else "int"
    if re.fullmatch(r"-?\d+\.\d+", a):
        return "float"
    for f in _DATE_FORMATS:
        try:
            dt.datetime.strptime(a, f)
            return "date:" + f
        except ValueError:
            pass
    if re.fullmatch(r"\[.*\]", a):
        return "list"
    if len(a) <= 2:
        return "short"
    if _PERSON_Q.search(question) and re.fullmatch(r"[A-Z][\w.'-]*( [A-Z][\w.'-]*){1,3}", core(a)):
        return "person"
    return "entity"


_STOP = frozenset("a an the of in on at to by for with and or is was were are be been who whom whose what which when where "
                  "how did does do this that these those from as his her its their".split())


def relation_words(question: str) -> frozenset[str]:
    """Lowercase content words of a sub-question that are not part of a name (capitalised words are dropped)."""
    words = re.findall(r"[A-Za-z][\w'-]*", question)
    return frozenset(w.lower() for i, w in enumerate(words) if (i == 0 or not w[0].isupper()) and w.lower() not in _STOP)


def build_pools(examples: Sequence[Mapping[str, Any]]) -> dict[str, list[tuple[str, str, frozenset[str]]]]:
    """Entity and person values from all examples: kind -> [(core value, example id, relation words)], sorted."""
    pools: dict[str, dict[tuple[str, str], frozenset[str]]] = {"person": {}, "entity": {}}
    for e in examples:
        for q, a in e["sub_task"].items():
            k = value_kind(a, q)
            if k in pools:
                pools[k].setdefault((core(a), str(e["id"])), relation_words(q))
    return {k: sorted((v, eid, rw) for (v, eid), rw in d.items()) for k, d in pools.items()}


def _rng(task_id: str, hop: int, attempt: int, seed: int) -> random.Random:
    h = hashlib.sha256(f"{seed}|{task_id}|{hop}|{attempt}".encode()).hexdigest()
    return random.Random(int(h[:16], 16))


# Optional plausibility ranking of entity wrong values (2026-10-16), set by `run.py prep` only: PLAUSIBILITY maps
# "<toolhop id>|<sub-question>" to {candidate: score} from a model outside the tested panel. The candidates are tried
# from the highest score down (ties in TOP_SIMILAR order) and the first that passes ``ok`` is used; without it the
# choice is the seeded draw. CANDIDATE_LOG, when a list, receives the candidates offered for each entity hop.
PLAUSIBILITY: Mapping[str, Mapping[str, float]] | None = None
CANDIDATE_LOG: list[dict[str, Any]] | None = None
# With PLAUSIBILITY set, PLAUSIBILITY_PICKS records per "<toolhop id>|<sub-question>" whether the entity hop was
# ranked by its scores ("ranked") or had no scores and kept the seeded draw ("seeded").
PLAUSIBILITY_PICKS: dict[str, str] = {}


def wrong_value(answer: str, question: str, kind: str, rng: random.Random, pools: Mapping[str, list[Any]],
                own_id: str, avoid: Sequence[str]) -> str | None:
    """A plausible wrong value of the same kind and format, avoiding every string in ``avoid``.

    Numbers, years and dates are shifted (same format). Names and other entities are drawn from the answers
    to other ToolHop sub-questions of the same kind, among the ``TOP_SIMILAR`` whose sub-question shares the
    most relation words with this one ("father", "directed", "park"), with this value's qualifier kept.
    """
    a = answer.strip()

    def ok(w: str) -> bool:
        if not w or canon(w) == canon(a):
            return False
        for x in avoid:
            if x and (contains(w, x) or contains(x, w) or canon(x) == canon(w)):
                return False
        return True

    ranked: list[str] | None = None
    for _ in range(40):
        if kind in ("int", "year"):
            n = int(a)
            d = rng.randint(3, 40) if kind == "year" else max(1, abs(n) // 3 + rng.randint(1, 9))
            w = str(n + d * rng.choice((-1, 1)))
            if kind == "int" and n >= 0 and int(w) < 0:
                w = str(n + d)
        elif kind == "float":
            x = float(a)
            w = str(round(x + rng.choice((-1, 1)) * max(1.0, abs(x) / 3 + rng.randint(1, 9)), 1))
        elif kind.startswith("date:"):
            f = kind[5:]
            d0 = dt.datetime.strptime(a, f)
            w = (d0 + dt.timedelta(days=rng.choice((-1, 1)) * rng.randint(40, 3000))).strftime(f)
            if "%d" in f and not re.search(r"\b0\d\b", a):
                w = re.sub(r"\b0(\d)\b", r"\1", w)
        elif kind in ("person", "entity"):
            if ranked is None:
                words, rel = len(core(a).split()), relation_words(question)
                sim: dict[str, float] = {}
                for v, eid, rw in pools[kind]:
                    if eid != own_id and abs(len(v.split()) - words) <= 1:
                        sim[v] = max(sim.get(v, 0.0), len(rw & rel) / max(1, len(rw | rel)))
                # ties broken by a hash of the hop and value, not alphabetically (2026-10-16: with most similarities
                # at 0, the alphabetical order offered "'Adud al-Dawla" and "-acinrsty" as a political party)
                cands = sorted(sim.items(), key=lambda x: (-x[1], hashlib.sha256(f"{own_id}|{question}|{x[0]}".encode()).hexdigest()))
                ranked = [v for v, _ in cands[:TOP_SIMILAR]]
                if CANDIDATE_LOG is not None and ranked:
                    CANDIDATE_LOG.append({"key": f"{own_id}|{question}", "question": question, "answer": a,
                                          "candidates": [v + qualifier(a) for v in ranked]})
                scores = (PLAUSIBILITY or {}).get(f"{own_id}|{question}")
                if PLAUSIBILITY is not None:
                    PLAUSIBILITY_PICKS[f"{own_id}|{question}"] = "ranked" if scores else "seeded"
                if scores:
                    order = sorted(range(len(ranked)), key=lambda i: (-scores.get(ranked[i] + qualifier(a), float("-inf")), i))
                    return next((ranked[i] + qualifier(a) for i in order if ok(ranked[i] + qualifier(a))), None)
            if not ranked:
                return None
            w = rng.choice(ranked) + qualifier(a)
        else:
            return None
        if ok(w):
            return w
    return None


# --------------------------------------------------------------------------- shadow chain


def input_pairs(ref_args: Mapping[str, Any], pairs: Sequence[tuple[str, str]], printed: str) -> list[tuple[str, str]]:
    """Relabelling pairs for a dependent call: true values that occur, exactly as written, in its arguments.

    A true value counts in the casing the dataset gives it, or in another casing (lower, upper, title) if an
    earlier tool printed it that way in the reference chain (``printed`` holds those outputs). The pair is
    then written in that casing on both sides.
    """
    out: list[tuple[str, str]] = []
    for a, b in pairs:
        for v in dict.fromkeys((a, a.lower(), a.upper(), a.title())):
            if (v == a or v in printed) and relabel(dict(ref_args), [(v, b)]) != dict(ref_args):
                pair = (v, same_casing(a, v, b))
                if pair not in out:
                    out.append(pair)
                break
    return out


def classify_and_run(source: str, name: str, ref_args: Mapping[str, Any], true_pairs_to_wrong: Sequence[tuple[str, str]],
                     ) -> dict[str, Any]:
    """Run hop's tool on the wrong-world version of its reference arguments; classify lookup versus compute.

    Lookup: the output on the wrong input equals (after the input echo is undone) the output on two junk inputs,
    so the tool does not know the wrong input. Compute: the output depends on the input.
    """
    wrong_args = relabel(dict(ref_args), true_pairs_to_wrong)
    dep_strings = [(a, b) for a, b in true_pairs_to_wrong if as_number(a) is None]
    dep_nums = [(a, b) for a, b in true_pairs_to_wrong if as_number(a) is not None]

    def junk_args(i: int) -> Any:
        pairs = [(b, JUNK[i]) for _, b in dep_strings] + [(b, str(JUNK_NUM[i])) for _, b in dep_nums]
        return relabel(wrong_args, pairs)

    calls = [wrong_args, junk_args(0), junk_args(1)]
    res = sandbox.run_calls([{"source": source, "func": name, "kwargs": kw} for kw in calls])

    def unecho(content: str, args: Any) -> str:
        out = content
        for leaf in sorted({str(x) for x in _leaves(args) if isinstance(x, (str, int, float)) and not isinstance(x, bool)},
                           key=lambda s: (-len(s), s)):
            if len(leaf) >= 1:
                out = out.replace(leaf, "<IN>")
        return out

    n, j0, j1 = (unecho(r["content"], kw) for r, kw in zip(res, calls))
    # A lookup must miss on the wrong input. Counting and one-element sums also give equal outputs on wrong and
    # junk inputs (0 f's in "Tom" and in junk), and shadowing them invented numbers (review round 2, 2026-10-16).
    lookup = looks_like_miss(res[0]["content"]) and ((n == j0 == j1) or looks_like_miss(res[1]["content"]))
    return {"wrong_args": wrong_args, "native_wrong": res[0], "kind": "lookup" if lookup else "compute"}


def natural_pair(true_value: Any, wrong_value: Any, answer: str) -> str | None:
    """The wrong counterpart of ``answer`` inside a compute tool's output, by aligning true and wrong outputs."""
    if isinstance(true_value, (str, int, float)) and not isinstance(true_value, bool):
        if canon(true_value) == canon(answer) or (as_number(answer) is not None and as_number(true_value) == as_number(answer)):
            return None if isinstance(wrong_value, (dict, list)) else str(wrong_value)
        if isinstance(true_value, str) and isinstance(wrong_value, str):
            i = true_value.find(answer)
            if i < 0:
                return None
            pre, post = true_value[:i], true_value[i + len(answer):]
            if wrong_value.startswith(pre) and wrong_value.endswith(post) and len(wrong_value) >= len(pre) + len(post):
                return wrong_value[len(pre): len(wrong_value) - len(post)] or None
        return None
    if isinstance(true_value, dict) and isinstance(wrong_value, dict) and true_value.keys() == wrong_value.keys():
        for key in true_value:
            if contains(content_of(true_value[key]), answer):
                got = natural_pair(true_value[key], wrong_value[key], answer)
                if got is not None:
                    return got
        return None
    if isinstance(true_value, list) and isinstance(wrong_value, list) and len(true_value) == len(wrong_value):
        if canon(content_of(true_value)) == canon(answer):
            return content_of(wrong_value)
        for t, w in zip(true_value, wrong_value):
            if contains(content_of(t), answer):
                got = natural_pair(t, w, answer)
                if got is not None:
                    return got
    if isinstance(true_value, list) and canon(content_of(true_value)) == canon(answer):
        return content_of(wrong_value)
    return None


def pairs_for(true: str, wrong: str) -> list[tuple[str, str]]:
    """Relabelling pairs for one hop value: the full value and, when both have one, the core without qualifier."""
    out = [(true, wrong)]
    ct, cw = core(true), core(wrong)
    if ct != true and cw != wrong and ct != cw and len(ct) >= 2:
        out.append((ct, cw))
    elif ct != true and cw == wrong and ct != cw:
        out.append((ct, cw))
    return out
