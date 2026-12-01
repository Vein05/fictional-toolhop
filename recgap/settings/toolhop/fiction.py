"""Fictional ToolHop (2026-11-12): the same examples in an invented world, so no hop value can come from memory.

Why: in the real tasks the faulted hop is a well-known fact, and after a flag agents often recall the true value
themselves (64% of DeepSeek Flash 1017's flagged runs with no backup), so recovery mixes memory with the fix.

What changes, per example:

- Names. Every capitalised word in the question, the sub-questions, the hop values and the reference outputs of
  lookup tools ("Champ", "Bailey", "Washington", "Redskins", "Island") is replaced by an invented word, the same one
  everywhere in the example. Small function words ("The", "of", "What") stay. Invented words come from a seeded
  syllable generator and never match a word in the ToolHop download or in the system word list.
- Years. Every year (1000 to 2100) in that text is shifted by one offset per example.
- Lookup tools (tables keyed on real inputs) are wrapped in their own source: the wrapper maps invented inputs back
  to real ones, runs the dataset's function and maps its output into the invented world. An input that still holds
  a real word from the map gets "no record", so a real name never reaches an invented answer.
- Compute tools (letter counts, year arithmetic) are not wrapped. They run on the invented values, so each later
  hop's value and the gold answer are recomputed in the invented world.
- Tool names and argument names are unchanged; descriptions, enums and defaults are relabelled.

The output is a file in ToolHop's own format. ``run.py prep --raw <file> --allow-other-raw`` turns it into tasks
with the usual wrong values (drawn from other examples' invented values), shadow chain and silence checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Sequence

from recgap.settings.toolhop import chain, sandbox, tasks as tasklib

FICTION_SEED = "toolhop-fiction-2026-11-12"
WORDS = Path("/usr/share/dict/words")
# Words that stay as they are when capitalised: question words, articles, prepositions, conjunctions, pronouns.
KEEP = frozenset("""a an the of in on at to by for with and or nor but is was were are be been being am who whom whose
what which when where why how did does do this that these those from as his her its their our your my i we you he she
it they them him me us into onto upon over under than then so if not no yes all any each every some such via per vs
de del la le los las el da di du van von der den des y e et""".split())
TOKEN = re.compile(r"[^\W\d_]+")
YEAR = re.compile(r"(?<![\w.])(1[0-9]{3}|20[0-9]{2}|2100)(?![\w.])")
ONSETS = ("b", "c", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v", "w", "z",
          "br", "dr", "gr", "kr", "pr", "tr", "st", "sh", "th", "vr", "zh")
VOWELS = ("a", "e", "i", "o", "u", "a", "e", "o", "ai", "ea", "ou", "y")
CODAS = ("", "", "", "n", "r", "l", "s", "m", "nd", "rk", "th", "sk", "x")
NO_RECORD = "Error: no matching record was found."


# --------------------------------------------------------------------------- invented words


def corpus_words(raw: Sequence[Mapping[str, Any]]) -> set[str]:
    """Every word (casefolded) anywhere in the ToolHop download: questions, sub-tasks, tool schemas, sources."""
    out: set[str] = set()
    for e in raw:
        text = json.dumps([e.get("question"), e.get("answer"), e.get("sub_task"), e.get("tools"), e.get("functions")],
                          ensure_ascii=False)
        out.update(w.casefold() for w in TOKEN.findall(text))
    return out


def system_words() -> set[str]:
    try:
        return {w.strip().casefold() for w in WORDS.read_text(encoding="utf-8", errors="ignore").splitlines() if w.strip()}
    except OSError:
        return set()


class Namer:
    """Invented words for one example: same input word, same invented word; never a known word; never reused."""

    def __init__(self, example_id: Any, banned: set[str]):
        self.example_id, self.banned = str(example_id), banned
        self.map: dict[str, str] = {}
        self.used: set[str] = set()

    def word(self, real: str) -> str:
        key = real.casefold()
        if key in self.map:
            return self.map[key]
        rng = random.Random(hashlib.sha256(f"{FICTION_SEED}|{self.example_id}|{key}".encode()).hexdigest())
        target = min(10, max(3, len(real)))
        for _ in range(500):
            w = ""
            while len(w) < target:
                w += rng.choice(ONSETS) + rng.choice(VOWELS) + rng.choice(CODAS)
            w = w[: target + 2]
            if w not in self.banned and w not in self.used:
                break
        else:  # pragma: no cover - 500 misses would mean the generator is broken
            raise RuntimeError(f"no invented word for {real!r}")
        self.used.add(w)
        self.map[key] = w
        return w

    def cased(self, real: str) -> str:
        w = self.word(real)
        if real.isupper() and len(real) > 1:
            return w.upper()
        return w[:1].upper() + w[1:] if real[:1].isupper() else w


def proper_words(text: str, generic: frozenset[str] | set[str] = frozenset()) -> list[str]:
    """Capitalised words that are not in KEEP or ``generic`` (single letters stay too)."""
    return [t for t in TOKEN.findall(str(text))
            if t[:1].isupper() and len(t) >= 2 and t.casefold() not in KEEP and t.casefold() not in generic]


def generic_words(e: Mapping[str, Any]) -> set[str]:
    """Words of one example that are ordinary vocabulary, not names: written in lowercase in its question or
    sub-questions, or part of a tool or argument name ("film", "journal", "ascii")."""
    out = {w for t in [e["question"], *e["sub_task"]] for w in TOKEN.findall(str(t)) if w.islower()}
    for t in (e.get("tools") or {}).values():
        names = [t.get("name", "")] + list(((t.get("parameters") or {}).get("properties") or {}))
        out.update(w.casefold() for n in names for w in re.split(r"[_\W\d]+", str(n)) if w)
    return out


def casings(pairs: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    """Each pair also in lower, upper and title case, as tools print values in any of these."""
    out: list[tuple[str, str]] = []
    for a, b in pairs:
        for x, y in ((a, b), (a.lower(), b.lower()), (a.upper(), b.upper()), (a.title(), b.title())):
            if x and x != y and (x, y) not in out:
                out.append((x, y))
    return out


# --------------------------------------------------------------------------- the lookup wrapper

WRAPPER = '''

import re as _fic_re

_FIC_IN = {fic_in}
_FIC_OUT = {fic_out}
_FIC_REAL = {fic_real}
_FIC_NO_RECORD = {no_record}


def _fic_map(value, pairs):
    pairs = [(a, b) for a, b in pairs if a and a != b]
    if not pairs:
        return value
    table = {{}}
    for a, b in pairs:
        table.setdefault(a, b)
    folded = {{}}
    for a, b in reversed(pairs):
        folded[a.casefold()] = (a, b)
    alts = sorted(table, key=lambda s: -len(s))
    pat = "(?<![A-Za-z0-9])(" + "|".join(_fic_re.escape(a) for a in alts) + ")(?![A-Za-z0-9])"  # the screen bans .compile
    nums = {{}}
    for a, b in pairs:
        if _fic_re.fullmatch(r"-?[0-9]+", a) and _fic_re.fullmatch(r"-?[0-9]+", b):
            nums[int(a)] = int(b)

    def sub(m):
        occ = m.group(1)
        if occ in table:
            return table[occ]
        a, b = folded.get(occ.casefold(), (occ, occ))
        if occ == a.lower():
            return b.lower()
        if occ == a.upper():
            return b.upper()
        if occ == a.title():
            return b.title()
        return b

    def one(v):
        if isinstance(v, dict):
            return {{(_fic_re.sub(pat, sub, k, flags=_fic_re.I) if isinstance(k, str) else k): one(x) for k, x in v.items()}}
        if isinstance(v, list):
            return [one(x) for x in v]
        if isinstance(v, tuple):
            return tuple(one(x) for x in v)
        if isinstance(v, bool) or v is None:
            return v
        if isinstance(v, int) and v in nums:
            return nums[v]
        if isinstance(v, str):
            return _fic_re.sub(pat, sub, v, flags=_fic_re.I)
        return v

    return one(value)


def _fic_has_real(value):
    if isinstance(value, dict):
        return any(_fic_has_real(k) or _fic_has_real(x) for k, x in value.items())
    if isinstance(value, (list, tuple)):
        return any(_fic_has_real(x) for x in value)
    if isinstance(value, str):
        return any(w.casefold() in _FIC_REAL for w in _fic_re.findall(r"[^\\W\\d_]+", value))
    return False


_fic_real_tool = {name}


def {name}(*args, **kwargs):
    if _fic_has_real(list(args)) or _fic_has_real(kwargs):
        return _FIC_NO_RECORD
    return _fic_map(_fic_real_tool(*_fic_map(list(args), _FIC_IN), **_fic_map(kwargs, _FIC_IN)), _FIC_OUT)
'''


def wrap_source(source: str, name: str, fic_in: list[tuple[str, str]], fic_out: list[tuple[str, str]],
                real_words: set[str]) -> str:
    return source + WRAPPER.format(fic_in=repr([list(p) for p in fic_in]), fic_out=repr([list(p) for p in fic_out]),
                                   fic_real=repr(sorted(real_words)), no_record=repr(NO_RECORD), name=name)


def relabel_schema(schema: Mapping[str, Any], pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """Descriptions, enums, defaults and examples relabelled; tool and argument names unchanged."""
    out = deepcopy(dict(schema))
    if "description" in out:
        out["description"] = chain.relabel(out["description"], pairs, case_insensitive=True)
    params = out.get("parameters") or {}
    for p in (params.get("properties") or {}).values():
        for key in ("description", "enum", "default", "examples", "items"):
            if key in p:
                p[key] = chain.relabel(p[key], pairs, case_insensitive=True)
    return out


# --------------------------------------------------------------------------- one example


def fictionalize(e: Mapping[str, Any], banned: set[str]) -> tuple[dict[str, Any] | None, str | None, dict[str, Any]]:
    """(invented example, None, info) or (None, reason, info)."""
    info: dict[str, Any] = {"id": str(e["id"])}
    why = tasklib.structural_reason(e) or (tasklib.screen_reasons(e) and "tool_code_rejected_by_screen")
    if why:
        return None, why, info
    subq, answers = list(e["sub_task"]), [str(a) for a in e["sub_task"].values()]
    schemas, sources = list(e["tools"].values()), list(e["functions"])
    hops = []
    for j, (q, a, src, sch) in enumerate(zip(subq, answers, sources, schemas)):
        got = chain.solve_hop(src, sch, q, a, answers[:j])
        if got is None:
            return None, "reference_call_not_found", info
        hops.append({"q": q, "a": a, "src": src, "schema": sch, **got})
    namer = Namer(e["id"], banned)
    generic = generic_words(e)
    rng = random.Random(hashlib.sha256(f"{FICTION_SEED}|{e['id']}|years".encode()).hexdigest())
    offset = rng.choice((-1, 1)) * rng.randint(7, 29)
    texts = [e["question"], *subq, *answers] + [h["content"] for h in hops]
    years = sorted({y for t in texts for y in YEAR.findall(str(t))})
    if any(int(y) + offset > 2100 or int(y) + offset < 1000 for y in years):
        offset = -abs(offset)
    year_pairs = [(y, str(int(y) + offset)) for y in years]

    def word_pairs(text_list: Sequence[str]) -> list[tuple[str, str]]:
        for t in text_list:
            for w in proper_words(t, generic):
                namer.cased(w)
        return [(real, namer.cased(real)) for real in sorted({w for t in text_list for w in proper_words(t, generic)})]

    # names in the question and sub-questions, then in each hop's value and reference output as the chain is built
    base = word_pairs([e["question"], *subq])
    answer_pairs: list[tuple[str, str]] = []  # (real hop value, invented hop value), for later hops' inputs
    fic_answers: list[str] = []
    functions: list[str] = []
    wrapped: list[int] = []
    for j, h in enumerate(hops):
        name = h["schema"]["name"]
        word_pairs([h["a"], h["content"]])
        names = casings([(r, namer.cased(r)) for r in sorted(namer_keys(namer, texts + [h["content"]]))])
        to_fic = names + year_pairs
        in_pairs = casings(answer_pairs) + to_fic
        fic_args = chain.relabel(h["args"], in_pairs, case_insensitive=True)
        native = sandbox.run_call(h["src"], name, fic_args)
        changed = fic_args != h["args"]
        is_lookup = changed and (native["status"] != "ok" or chain.looks_like_miss(native["content"])
                                 or not chain.output_has_answer(native["content"], native_answer(h, fic_args, native)))
        if not changed:
            # same input in both worlds: wrap only if its output shows real names or years
            is_lookup = any(chain.contains(h["content"], r) for r, _ in to_fic)
        if is_lookup:
            back = [(b, a) for a, b in in_pairs]
            real_words = {r.casefold() for r, _ in names} - {f.casefold() for _, f in names}
            src = wrap_source(h["src"], name, back, to_fic, real_words)
            r = sandbox.run_call(src, name, fic_args)
            fa = chain.relabel(h["a"], to_fic, case_insensitive=True)
            if r["status"] != "ok" or not chain.output_has_answer(r["content"], fa):
                return None, f"wrapped_lookup_{j}_lacks_invented_answer", info
            functions.append(src + example_comment(name, fic_args))
            wrapped.append(j)
        else:
            if native["status"] != "ok" or chain.looks_like_miss(native["content"]):
                return None, f"compute_{j}_fails_on_invented_input", info
            fa = chain.natural_pair(h["value"], native["value"], h["a"]) if changed else h["a"]
            if fa is None:
                return None, f"compute_{j}_output_not_aligned", info
            functions.append(h["src"] + example_comment(name, fic_args))
        fic_answers.append(fa)
        answer_pairs += chain.pairs_for(h["a"], fa) if fa != h["a"] else []
    names = casings([(r, namer.cased(r)) for r in sorted(namer_keys(namer, texts))])
    to_fic = names + year_pairs
    fq = chain.relabel(e["question"], to_fic, case_insensitive=True)
    # later sub-questions quote earlier real values ("subtracting 8 from 6191"); prep searches them for arguments
    fsub = [chain.relabel(q, casings(answer_pairs) + to_fic, case_insensitive=True) for q in subq]
    if len(set(fsub)) != len(fsub):
        return None, "sub_questions_collide", info
    leftover = [w for t in [fq, *fsub, *fic_answers] for w in proper_words(t) if w.casefold() in namer.map]
    if leftover:
        return None, "real_word_left_in_text", info
    if chain.canon(fic_answers[-1]) == chain.canon(answers[-1]):
        info["gold_unchanged"] = True
    out = {"id": e["id"], "question": fq, "answer": fic_answers[-1],
           "sub_task": dict(zip(fsub, fic_answers)),
           "tools": dict(zip(fsub, [relabel_schema(h["schema"], to_fic) for h in hops])),
           "functions": functions, "domain": e.get("domain"), "answer_type": e.get("answer_type"),
           "previous_answer_type": e.get("previous_answer_type"),
           "fiction": {"seed": FICTION_SEED, "year_offset": offset, "wrapped_hops": wrapped,
                       "real_question": e["question"], "real_answer": str(e["answer"]),
                       "name_pairs": [list(p) for p in sorted({(r, namer.cased(r)) for r in namer_keys(namer, texts)})]}}
    info.update(wrapped=wrapped, n_names=len(out["fiction"]["name_pairs"]))
    return out, None, info


def example_comment(name: str, args: Mapping[str, Any]) -> str:
    """The invented reference call as an example-call comment, which ``chain.solve_hop`` tries first: the tool's own
    string constants are real names, so its usual argument search finds nothing in an invented question."""
    return "\n# " + name + "(" + ", ".join(f"{k}={v!r}" for k, v in args.items()) + ")\n"


def namer_keys(namer: Namer, texts: Sequence[str]) -> set[str]:
    """Real capitalised words seen so far, in the casing they first appear in the given texts."""
    seen: dict[str, str] = {}
    for t in texts:
        for w in proper_words(t):
            if w.casefold() in namer.map:
                seen.setdefault(w.casefold(), w)
    for key in namer.map:
        seen.setdefault(key, key[:1].upper() + key[1:])
    return set(seen.values())


def native_answer(h: Mapping[str, Any], fic_args: Any, native: Mapping[str, Any]) -> str:
    """What a compute tool's invented answer would be, for the lookup test: aligned with the real output, if it can be."""
    if native.get("status") != "ok":
        return h["a"]
    got = chain.natural_pair(h["value"], native.get("value"), h["a"])
    return got if got is not None else h["a"] + " (no aligned value)"


# --------------------------------------------------------------------------- CLI


def cmd_build(args: argparse.Namespace) -> None:
    raw_path = Path(args.raw)
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    banned = corpus_words(raw) | system_words()
    if args.ids:
        keep = {str(i) for i in json.loads(Path(args.ids).read_text())}
        raw = [e for e in raw if f"toolhop-{e['id']}" in keep or str(e["id"]) in keep]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda e: fictionalize(e, banned), raw))
    examples = [x for x, _, _ in results if x]
    reasons: dict[str, int] = {}
    for _, r, _ in results:
        reasons[r or "built"] = reasons.get(r or "built", 0) + 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(examples, ensure_ascii=False, indent=1), encoding="utf-8")
    report = {"source": str(raw_path), "source_sha256": digest, "seed": FICTION_SEED, "examples_in": len(raw),
              "built": len(examples), "reasons": dict(sorted(reasons.items(), key=lambda x: -x[1])),
              "system_word_list": str(WORDS) if WORDS.exists() else None, "banned_words": len(banned),
              "gold_unchanged": sum(bool(i.get("gold_unchanged")) for _, _, i in results),
              "output_sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
    out.with_name(out.stem + "-report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the invented-world ToolHop file")
    b.add_argument("--raw", default="data/settings/toolhop/raw/data/ToolHop.json")
    b.add_argument("--out", required=True)
    b.add_argument("--ids", default="", help="JSON list of example ids (toolhop-<id> or <id>) to build; default all")
    b.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)
    if args.cmd == "build":
        cmd_build(args)


if __name__ == "__main__":
    main(sys.argv[1:])
