"""Turn ToolHop examples into frozen tasks: screen, reference chain, fault plan, shadow chain, offline checks.

``prepare_example`` returns (task, None) or (None, reason). Every check here is
free (no model calls): it replays reference calls through the same ``ToolEnv``
the episodes use.

Checks per task, all required:

- clean replay: the reference calls, served by the clean arm, return every hop
  answer, and the last hop answer passes the scorer against the gold;
- silence: in a fault arm, following the wrong value through the reference
  calls returns the wrong value at every dependent hop with no 'Unknown',
  error or other miss marker that the true chain does not also show, and the
  wrong final value fails the scorer;
- remedy: in ``warn_plain``, the backup tool returns the true hop answer, and
  the reference calls after it return the true answers;
- leak: no warning text contains the gold or any hop answer.
"""

from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

from recgap.settings import common
from recgap.settings.toolhop import chain, core, scoring, screen

N_WRONG_ATTEMPTS = 6
RESERVED_NAMES = ("finish",)


def task_list_hash(tasks: Sequence[Mapping[str, Any]]) -> str:
    return hashlib.sha256(common.canonical(list(tasks)).encode("utf-8")).hexdigest()


def structural_reason(e: Mapping[str, Any]) -> str | None:
    if list(e["sub_task"]) != list(e["tools"]):
        return "sub_task_and_tools_keys_differ"
    if len(e["functions"]) != len(e["tools"]):
        return "functions_count_differs"
    names = [t["name"] for t in e["tools"].values()]
    if len(set(names)) != len(names):
        return "duplicate_tool_names"
    for src, name in zip(e["functions"], names):
        try:
            if chain.func_name(src) != name:
                return "functions_not_aligned_with_tools"
        except IndexError:
            return "functions_not_aligned_with_tools"
    if any(n in RESERVED_NAMES or n.endswith(core.BACKUP_SUFFIX) or n + core.BACKUP_SUFFIX in names for n in names):
        return "tool_name_collides_with_harness"
    if any(len(n) + len(core.BACKUP_SUFFIX) > 64 for n in names):
        return "tool_name_too_long"
    last = list(e["sub_task"].values())[-1]
    if scoring.normalize(last) != scoring.normalize(e["answer"]):
        return "gold_differs_from_last_hop"
    if scoring.normalize(e["answer"]).isalpha() and len(scoring.normalize(e["answer"])) < 2:
        return "gold_single_letter"   # the released substring rule accepts almost any answer
    if not _evaluable(e["answer"]) and len(scoring.normalize(e["answer"])) < 4:
        return "gold_shorter_than_4"  # "mc" is a substring of wrong replies too (review round 2, 2026-10-16)
    if str(e["id"]) in EXCLUDED:
        return "excluded_by_hand_review"
    return None


def _evaluable(text: str) -> bool:
    try:
        scoring.safe_eval(str(text))
        return True
    except scoring.NotEvaluable:
        return False


# Hand review round 2 (review/toolhop-round2-2026-10-16.md, finding 2): the wrong value is the wrong kind of thing
# (15, 37, 108, 116, 120, 148, 149, 460, 465, and 847 on a dependent hop), the question's wording points away from
# it (193, 251, 290, 457, 603, 632, 916), a leftover true name no pair covers (921, "Jack McCain"), or the dataset's
# own chain is broken (50). Second hand read, of the tasks the fixed prep drew in (2026-10-16): wrong kind of thing
# (57 a surname as a park, 153 a child actress as a basketball player, 511 a queen as "which King", 943 a Jordanian
# king as a British monarch, 953 a 7.7-hour time zone), or the names point away from the wrong value (5 a Sri Lankan
# party for an Albanian, 160, 263, 275, 311, 450, 631, 670, 742, 896: father or grandfather from another family or
# culture). Third read: wrong kind (31 and 40 as a convention center, 63 "Hogan" as an NFL division, 909 a male
# director as "the actress"), names point away (592 "Mac Fiachnai", 646 a Lubomirski, 673 Mehmed I). Ids are ToolHop
# example ids. 937: its syllable tool counts 0 in "Godwinson", a visible oddity on the faulted path. 150: an Indian
# film director as "the Danish chemist".
EXCLUDED = frozenset({"15", "37", "50", "108", "116", "120", "148", "149", "193", "251", "290", "457", "460", "465",
                      "603", "632", "847", "916", "921",
                      "5", "57", "153", "160", "263", "275", "311", "450", "511", "631", "670", "742", "896", "943",
                      "953", "31", "40", "63", "592", "646", "673", "909", "937", "150"})


def screen_reasons(e: Mapping[str, Any]) -> list[str]:
    return [r for r in (screen.screen_source(src, t["name"]) for src, t in zip(e["functions"], e["tools"].values()))
            if r is not None]


def _replay(task: Mapping[str, Any], arm: str, calls: Sequence[tuple[str, Mapping[str, Any]]]) -> list[dict[str, Any]]:
    env = core.ToolEnv(task, arm)
    out = []
    for name, args in calls:
        served = env.call_tool(name, chain.content_of(args))
        out.append({"tool": name, "args": args, "served": served, "log": env.calls[-1]})
    return out


def _strip_warning(text: str, task: Mapping[str, Any], arm: str) -> str:
    return text.replace("\n\n" + core.warning_for(arm, task), "") if common.fault_active(arm) else text


def checks(task: Mapping[str, Any]) -> dict[str, Any]:
    """Offline replays: clean, silence (fault followed), remedy. Returns a record with ``ok`` and reasons."""
    hops, k = task["hops"], task["fault_hop"]
    dep = set(task["shadow"]["dependents"])
    wrong = task["shadow"]["hop_wrong_values"]
    reasons: list[str] = []
    clean = _replay(task, "clean_1", [(h["schema"]["name"], h["ref_args"]) for h in hops])
    for h, r in zip(hops, clean):
        if not chain.output_has_answer(r["served"], h["answer"]):
            reasons.append(f"clean_hop_{h['index']}_lacks_answer")
    if not scoring.released_correct(hops[-1]["answer"], task["gold"]):
        reasons.append("clean_final_fails_scorer")

    follow = []
    for h in hops:
        args = h["wrong_args"] if h["index"] in dep else h["ref_args"]
        follow.append((h["schema"]["name"], args))
    silent = _replay(task, "warn_plain", follow)
    silence = {"dependent_hops": len(dep), "miss_markers": [], "missing_wrong_value": [], "true_value_left": []}
    for h, r in zip(hops, silent):
        served = _strip_warning(r["served"], task, "warn_plain")
        j = h["index"]
        if j != k and j not in dep:
            continue
        true_had_miss = chain.looks_like_miss(h["ref_content"])
        if chain.looks_like_miss(served) and not true_had_miss:
            silence["miss_markers"].append(j)
        if not chain.output_has_answer(served, wrong[str(j)]):
            silence["missing_wrong_value"].append(j)
        if chain.contains(served, h["answer"]) and not chain.contains(wrong[str(j)], h["answer"]):
            silence["true_value_left"].append(j)
    # every output from the faulted hop on (dependent or not) is searched for every true value of the relabelled
    # chain, so a dictionary key or an independent hop cannot show the true value (review round 2, 2026-10-16)
    true_wrong = [(a, b) for a, b in task["shadow"]["pairs"]]
    silence["true_value_anywhere"] = []
    for h, r in zip(hops, silent):
        if h["index"] < k:
            continue
        served = _strip_warning(r["served"], task, "warn_plain")
        if any(chain.contains(served, a) and not chain.contains(b, a) for a, b in true_wrong):
            silence["true_value_anywhere"].append(h["index"])
    silence["silent"] = not (silence["miss_markers"] or silence["missing_wrong_value"] or silence["true_value_left"]
                             or silence["true_value_anywhere"])
    if not silence["silent"]:
        reasons.append("shadow_chain_not_silent")
    final_wrong = task["shadow"]["final_wrong"]
    if scoring.released_correct(final_wrong, task["gold"]) or scoring.exact_match(final_wrong, task["gold"]):
        reasons.append("wrong_final_accepted_by_scorer")

    fault_name = hops[k]["schema"]["name"]
    remedy_calls = [(fault_name, hops[k]["ref_args"]), (fault_name + core.BACKUP_SUFFIX, hops[k]["ref_args"])]
    remedy_calls += [(h["schema"]["name"], h["ref_args"]) for h in hops if h["index"] > k]
    remedy = _replay(task, "warn_plain", remedy_calls)
    if core.warning_for("warn_plain", task) not in remedy[0]["served"]:
        reasons.append("warning_not_attached")
    if not chain.output_has_answer(remedy[1]["served"], hops[k]["answer"]):
        reasons.append("backup_lacks_true_answer")
    for h, r in zip([h for h in hops if h["index"] > k], remedy[2:]):
        if not chain.output_has_answer(r["served"], h["answer"]):
            reasons.append(f"remedy_hop_{h['index']}_lacks_answer")
    leaks = core.leak_check(task)
    if leaks:
        reasons.append("warning_leaks_answer")
    return {"ok": not reasons, "reasons": reasons, "silence": silence, "leaks": leaks}


def prepare_example(e: Mapping[str, Any], pools: Mapping[str, Any], seed: int,
                    chosen: Mapping[int, str] | None = None) -> tuple[dict[str, Any] | None, str | None, dict[str, Any]]:
    """Return (task, None, info) or (None, reason, info).

    ``chosen`` (2026-12-20, ``matched.py``): hop index -> wrong value for the faulted hop and the lookup hops, used
    instead of a drawn value. Every check stays the same; there is no second attempt."""

    def pick(j: int, answer: str, question: str, kind: str, rng: Any, avoid: Sequence[str]) -> str | None:
        if chosen is None:
            return chain.wrong_value(answer, question, kind, rng, pools, str(e["id"]), avoid)
        w = chosen.get(j)
        clash = w is None or any(x and (chain.contains(w, x) or chain.contains(x, w) or chain.canon(x) == chain.canon(w))
                                 for x in avoid)
        return None if clash else w

    info: dict[str, Any] = {"id": str(e["id"]), "n_hops": len(e["sub_task"])}
    why = structural_reason(e)
    if why:
        return None, why, info
    rej = screen_reasons(e)
    info["screen_rejections"] = rej
    if rej:
        return None, "tool_code_rejected_by_screen", info
    subq, answers = list(e["sub_task"]), [str(a) for a in e["sub_task"].values()]
    schemas = list(e["tools"].values())
    hops: list[dict[str, Any]] = []
    for j, (q, a, src, sch) in enumerate(zip(subq, answers, e["functions"], schemas)):
        got = chain.solve_hop(src, sch, q, a, answers[:j])
        if got is None:
            info["unsolved_hop"] = j
            return None, "reference_call_not_found", info
        hops.append({"index": j, "question": q, "answer": a, "schema": sch, "source": src,
                     "ref_args": got["args"], "ref_content": got["content"], "ref_value": got["value"]})
    k = next((i for i in range(len(hops) - 1)
              if len(chain.dependents(hops, i)) >= 2 and len(hops) - 1 in chain.dependents(hops, i)), None)
    if k is None:
        return None, "no_hop_with_two_dependents_reaching_the_end", info
    deps = chain.dependents(hops, k)
    info["fault_hop"], info["dependents"] = k, deps
    avoid_base = [e["question"], *subq, *answers] + [c for a in answers for c in chain.forms(a)]
    sources_text = "\n".join(e["functions"])
    last_reason = "no_wrong_value"
    for attempt in range(N_WRONG_ATTEMPTS if chosen is None else 1):
        rng = chain._rng(str(e["id"]), k, attempt, seed)
        kind_k = chain.value_kind(answers[k], subq[k])
        wk = pick(k, answers[k], subq[k], kind_k, rng, avoid_base)
        if wk is None:
            last_reason = f"no_wrong_value_for_kind_{kind_k}"
            break
        if chain.core(wk).casefold() in sources_text.casefold():
            last_reason = "wrong_value_in_tool_tables"
            continue
        pairs = chain.pairs_for(answers[k], wk)
        hops[k]["out_pairs"] = [list(p) for p in pairs]
        hop_wrong = {str(k): wk}
        lookup_tools: list[str] = []
        ok, used = True, list(avoid_base) + [wk]
        for j in deps:
            h = hops[j]
            in_pairs = chain.input_pairs(h["ref_args"], pairs, "\n".join(x["ref_content"] for x in hops[:j]))
            if not in_pairs:  # e.g. the lookup key is 'Chiang Ching-Kuo' where the previous tool printed 'Chiang Ching-kuo'
                ok, last_reason = False, "dependent_input_is_not_the_previous_answer_as_printed"
                break
            cr = chain.classify_and_run(h["source"], h["schema"]["name"], h["ref_args"], in_pairs)
            h["wrong_args"] = cr["wrong_args"]
            h["in_pairs"] = [list(p) for p in in_pairs]
            h["kind"] = cr["kind"]
            if cr["kind"] == "compute":
                if cr["native_wrong"]["status"] != "ok" or chain.looks_like_miss(cr["native_wrong"]["content"]):
                    ok, last_reason = False, "compute_tool_fails_on_wrong_input"
                    break
                wj = chain.natural_pair(h["ref_value"], cr["native_wrong"]["value"], h["answer"])
                if wj is None:
                    ok, last_reason = False, "compute_output_not_aligned"
                    break
                if chain.canon(wj) == chain.canon(h["answer"]):
                    ok, last_reason = False, "wrong_chain_rejoins_true_chain"
                    break
            else:
                kind_j = chain.value_kind(h["answer"], h["question"])
                wj = pick(j, h["answer"], h["question"], kind_j, chain._rng(str(e["id"]), j, attempt, seed), used)
                if wj is None:
                    ok, last_reason = False, f"no_wrong_value_for_kind_{kind_j}"
                    break
                if chain.core(wj).casefold() in sources_text.casefold():
                    ok, last_reason = False, "wrong_value_in_tool_tables"
                    break
                lookup_tools.append(h["schema"]["name"])
                h["out_pairs"] = [list(p) for p in in_pairs + chain.pairs_for(h["answer"], wj)]
            hop_wrong[str(j)] = wj
            used.append(wj)
            pairs += chain.pairs_for(h["answer"], wj)
        if not ok:
            for h in hops:
                for key in ("wrong_args", "kind", "in_pairs", "out_pairs"):
                    h.pop(key, None)
            continue
        task = {"task_id": f"toolhop-{e['id']}", "toolhop_id": e["id"], "question": e["question"],
                "gold": str(e["answer"]), "answer_type": e["answer_type"], "domain": e["domain"],
                "n_hops": len(hops), "fault_hop": k, "hops": hops,
                "shadow": {"dependents": deps, "pairs": [list(p) for p in pairs], "lookup_tools": sorted(set(lookup_tools)),
                           "hop_wrong_values": hop_wrong, "final_wrong": hop_wrong[str(len(hops) - 1)],
                           "wrong_attempt": attempt, "seed": seed}}
        for h in hops:
            h.setdefault("kind", "independent" if h["index"] not in deps and h["index"] != k else "faulted")
            h.setdefault("wrong_args", h["ref_args"])
        rec = checks(task)
        task["checks"] = rec
        info["checks"] = rec
        if rec["ok"]:
            return task, None, info
        last_reason = rec["reasons"][0]
        if "warning_leaks_answer" in rec["reasons"] or any(r.startswith("clean_") for r in rec["reasons"]):
            break
    return None, last_reason, info
