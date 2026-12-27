"""Matched wrong values (2026-12-20, spec/matched_wrong_values.md): the same wrong value in both ToolHop worlds.

In the November fictional tasks the wrong values were drawn again from other fictional examples, so the two worlds
differ in how wrong values were chosen. Here each fictional task gets the real task's own wrong values, passed through
the same mapping that made the task fictional: the example's invented word for each name and its year offset. Values
of compute tools (letter counts, year arithmetic) follow from running the tool, as before. The real tasks are the
frozen ones, unchanged. A task that fails any check is dropped from both worlds.

    python3 -m recgap.settings.toolhop.matched --out data/settings/toolhop/tasks-matched-2026-12-20
writes <out>/real/tasks.json, <out>/fictional/tasks.json (same task ids, same order) and <out>/report.json. Free.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from recgap.settings.toolhop import chain, fiction, tasks as tasklib

DATA = Path("data/settings/toolhop")
RAW = DATA / "raw/data/ToolHop.json"
FICTION = DATA / "fiction-2026-11-12/ToolHop-fiction.json"
LAST_YEAR = 2026  # a later year would look wrong in one world only
REAL_TASKS, FICTION_TASKS = DATA / "tasks-silent-2026-10-16", DATA / "tasks-fiction-2026-11-12"


class Mapper:
    """The real-to-invented mapping of one example, extended to words its own text does not hold."""

    def __init__(self, real_example: Mapping[str, Any], fic_example: Mapping[str, Any], banned: set[str]):
        info = fic_example["fiction"]
        self.offset = int(info["year_offset"])
        self.generic = fiction.generic_words(real_example)
        self.namer = fiction.Namer(real_example["id"], banned)
        for real, invented in info["name_pairs"]:
            self.namer.map[real.casefold()] = invented.casefold()
            self.namer.used.add(invented.casefold())

    def __call__(self, value: str) -> str:
        words = fiction.proper_words(value, self.generic)
        names = fiction.casings([(w, self.namer.cased(w)) for w in dict.fromkeys(words)])
        years = [(y, str(int(y) + self.offset)) for y in dict.fromkeys(fiction.YEAR.findall(value))]
        return chain.relabel(value, names + years, case_insensitive=True) if names or years else value


def real_drawn(task: Mapping[str, Any]) -> dict[int, str]:
    """The real task's wrong values that were chosen, not computed: the faulted hop and the lookup hops after it."""
    wrong = task["shadow"]["hop_wrong_values"]
    return {h["index"]: wrong[str(h["index"])] for h in task["hops"]
            if str(h["index"]) in wrong and h["kind"] in ("faulted", "lookup")}


def uneven_reason(real: Mapping[int, str], invented: Mapping[int, str], generic: set[str]) -> str | None:
    """A cue the mapped value has and the real one lacks: part of a real name left in it, or a year in the future."""
    for j, w in real.items():
        kept = {t.casefold() for t in fiction.TOKEN.findall(w)} & {t.casefold() for t in fiction.TOKEN.findall(invented[j])}
        if any(len(t) > 1 and t not in fiction.KEEP and t not in generic for t in kept):
            return "part_of_a_real_name_left"
        if any(int(y) > LAST_YEAR for y in fiction.YEAR.findall(invented[j])):
            return "invented_year_in_the_future"
    return None


def build_one(real: Mapping[str, Any], raw: Mapping[str, Any], fic: Mapping[str, Any], banned: set[str], seed: int
              ) -> tuple[dict[str, Any] | None, str | None, dict[str, Any]]:
    mapper = Mapper(raw, fic, banned)
    chosen = {j: mapper(w) for j, w in real_drawn(real).items()}
    uneven = uneven_reason(real_drawn(real), chosen, mapper.generic)
    if uneven:
        return None, uneven, {"task_id": real["task_id"], "chosen": chosen, "why": uneven}
    task, why, info = tasklib.prepare_example(fic, {}, seed, chosen=chosen)
    info = {"task_id": real["task_id"], "chosen": chosen, "why": why}
    if task is None:
        return None, why, info
    if task["fault_hop"] != real["fault_hop"] or task["shadow"]["dependents"] != real["shadow"]["dependents"]:
        return None, "fault_or_dependents_differ_between_worlds", {**info, "why": "fault_or_dependents_differ_between_worlds"}
    if [h["kind"] for h in task["hops"]] != [h["kind"] for h in real["hops"]]:
        return None, "tool_kind_differs_between_worlds", {**info, "why": "tool_kind_differs_between_worlds"}
    return task, None, info


def build() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    raw_list = json.loads(RAW.read_text(encoding="utf-8"))
    raw = {str(e["id"]): e for e in raw_list}
    fic = {str(e["id"]): e for e in json.loads(FICTION.read_text(encoding="utf-8"))}
    real_file, fic_file = (json.loads((p / "tasks.json").read_text()) for p in (REAL_TASKS, FICTION_TASKS))
    fic_ids = {t["task_id"] for t in fic_file["tasks"]}
    banned = fiction.corpus_words(raw_list) | fiction.system_words()
    reals, fics, infos = [], [], []
    for t in real_file["tasks"]:
        if t["task_id"] not in fic_ids:
            continue
        i = str(t["toolhop_id"])
        new, _, info = build_one(t, raw[i], fic[i], banned, fic_file["seed"])
        infos.append(info)
        if new is not None:
            reals.append(t)
            fics.append(new)
    return reals, fics, infos, real_file, fic_file


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True)
    args = p.parse_args()
    reals, fics, infos, real_file, fic_file = build()
    out = Path(args.out)
    for world, ts, src in (("real", reals, real_file), ("fictional", fics, fic_file)):
        (out / world).mkdir(parents=True, exist_ok=True)
        meta = {k: v for k, v in src.items() if k not in ("tasks", "sha256", "n", "selection")}
        doc = {**meta, "sha256": tasklib.task_list_hash(ts), "n": len(ts), "wrong_values": "matched-2026-12-20", "tasks": ts}
        (out / world / "tasks.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    reasons: dict[str, int] = {}
    for i in infos:
        reasons[i["why"] or "kept"] = reasons.get(i["why"] or "kept", 0) + 1
    report = {"matching_tasks": len(infos), "kept": len(reals), "reasons": reasons,
              "dropped": [i for i in infos if i["why"]],
              "sha256": {w: hashlib.sha256((out / w / "tasks.json").read_bytes()).hexdigest() for w in ("real", "fictional")}}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
