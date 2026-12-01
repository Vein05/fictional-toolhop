"""CLI for the ToolHop setting: prep (free), run (paid), score (free).

    python3 -m recgap.settings.toolhop.run prep --out data/settings/toolhop/tasks-silent-2026-10-16 --tasks 100
    python3 -m recgap.settings.toolhop.run run --out DIR --model haiku-5.5 --tasks 10 --ceiling-usd 0.50 --confirm-paid-run
    python3 -m recgap.settings.toolhop.run score --out DIR

``prep`` reads the pinned download (``data/settings/toolhop/raw/data/ToolHop.json``, checked against its
sha256) through a separate ``python3 -I`` process, screens and executes the tool code in the sandbox, builds
every eligible task with its fault plan and shadow chain, runs the offline checks, and freezes a seeded
selection to ``tasks.json`` with its sha256. No model calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import signal
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from recgap.settings import common
from recgap.settings.toolhop import chain, core, sandbox, screen, tasks as tasklib

RAW = Path("data/settings/toolhop/raw/data/ToolHop.json")
RAW_SHA256 = "0a51f71a44b7025645e452123af3caf2e348301922af91778e268db0188a7fab"
HF_REVISION = "b439d7279af359fda46e8117ae4f0245b75f5c6b"
DEFAULT_ARMS = common.ARMS + ("warn_late1", "warn_late2")  # warn_late4 only when asked for (2026-10-17)
MAX_PROMPT_TOKENS = 20_000  # tools (up to about 5k tokens) plus 16 turns of tool results and replies


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def git_dirty(path: str = ".") -> bool:
    try:
        return bool(subprocess.run(["git", "status", "--porcelain", "--", path], capture_output=True, text=True,
                                   check=True).stdout.strip())
    except Exception:  # noqa: BLE001
        return True


def code_sha256() -> str:
    h = hashlib.sha256()
    for f in sorted(Path("recgap/settings").rglob("*.py")):
        h.update(str(f).encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def _save_json(path: Path, value: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def load_tasks(out: Path) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
    data = json.loads((out / "tasks.json").read_text(encoding="utf-8"))
    if tasklib.task_list_hash(data["tasks"]) != data["sha256"]:
        raise SystemExit("tasks.json does not match its recorded sha256")
    return data["tasks"], data["sha256"], data


# --------------------------------------------------------------------------- prep


def read_examples(raw: Path, work: Path) -> tuple[list[dict[str, Any]], str]:
    jsonl = work / "examples.jsonl"
    proc = subprocess.run([sys.executable, "-I", str(Path(__file__).with_name("extract_raw.py")), str(raw), str(jsonl)],
                          capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    examples = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    jsonl.unlink()
    return examples, info["sha256"]


def key_case_sensitivity(task: dict[str, Any]) -> dict[str, Any]:
    """Does the faulted hop's tool still answer when its string arguments are lowercased? (exact-key lookups do not)"""
    hop = task["hops"][task["fault_hop"]]
    low = json.loads(json.dumps(hop["ref_args"]).lower())
    if low == hop["ref_args"]:
        return {"applicable": False}
    r = sandbox.run_call(hop["source"], hop["schema"]["name"], low)
    return {"applicable": True, "answers_lowercased": r["status"] == "ok" and chain.output_has_answer(r["content"], hop["answer"])}


def plausibility_report(path: str, rows: list[dict[str, Any]], selected: list[dict[str, Any]]) -> dict[str, Any]:
    """Score file identity, and per entity hop of the selected tasks whether its wrong value was ranked by a score
    or kept the seeded draw (numbers, dates and compute outputs are never scored)."""
    picks = Counter(chain.PLAUSIBILITY_PICKS[key] for t in selected for j in t["shadow"]["hop_wrong_values"]
                    if (key := f"{t['toolhop_id']}|{t['hops'][int(j)]['question']}") in chain.PLAUSIBILITY_PICKS)
    return {"file": path, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "rows": len(rows),
            "scoring_models": sorted({str(r.get("model")) for r in rows}),
            "entity_hops_ranked": picks.get("ranked", 0), "entity_hops_seeded": picks.get("seeded", 0)}


def cmd_prep(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = Path(args.raw)
    examples, digest = read_examples(raw, out)
    if digest != RAW_SHA256 and not args.allow_other_raw:
        sys.exit(f"raw file sha256 {digest} is not the pinned {RAW_SHA256}")
    pools = chain.build_pools(examples)
    plaus_rows = [json.loads(line) for line in open(args.plausibility) if line.strip()] if args.plausibility else []
    if args.plausibility:
        chain.PLAUSIBILITY = {r["key"]: r["scores"] for r in plaus_rows}
        chain.PLAUSIBILITY_PICKS.clear()
    if args.log_candidates:
        chain.CANDIDATE_LOG = []

    def one(e: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None, dict[str, Any]]:
        return tasklib.prepare_example(e, pools, args.seed)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(one, examples))
    eligible = sorted([t for t, _, _ in results if t], key=lambda t: int(t["toolhop_id"]))
    if chain.CANDIDATE_LOG is not None:
        with open(args.log_candidates, "w") as f:
            for row in {r["key"]: r for r in chain.CANDIDATE_LOG}.values():
                f.write(json.dumps(row) + "\n")
    reasons = Counter(r or "eligible" for _, r, _ in results)

    n_funcs = sum(len(e["functions"]) for e in examples)
    screen_fail: Counter = Counter()
    for e in examples:
        for src, t in zip(e["functions"], (e["tools"] or {}).values()):
            why = screen.screen_source(src, t["name"])
            if why:
                screen_fail[why.split(":")[0] if not why.startswith("import_not_allowed") else why] += 1
    executed = sum(1 for t, _, info in results for _ in (t or {}).get("hops", []))
    silence_reached = [info["checks"]["silence"]["silent"] for _, _, info in results if "checks" in info]
    case = [key_case_sensitivity(t) for t in eligible]
    applicable = [c for c in case if c["applicable"]]
    by_hops: dict[str, dict[str, int]] = defaultdict(lambda: {"examples": 0, "screen_pass": 0, "eligible": 0})
    for e, (t, r, info) in zip(examples, results):
        key = str(len(e["sub_task"] or {}))
        by_hops[key]["examples"] += 1
        if not tasklib.screen_reasons(e):
            by_hops[key]["screen_pass"] += 1
        if t:
            by_hops[key]["eligible"] += 1
    report = {
        "upstream": {"dataset": "bytedance-research/ToolHop", "revision": HF_REVISION, "file": str(raw), "sha256": digest,
                     "examples": len(examples)},
        "seed": args.seed, "sandbox": sandbox.SANDBOX_KIND, "allowed_imports": sorted(screen.ALLOWED_IMPORTS),
        "functions": {"total": n_funcs, "pass_screen": n_funcs - sum(screen_fail.values()),
                      "rejected_by_reason": dict(screen_fail.most_common()),
                      "executed_with_found_reference_call_in_eligible_tasks": executed},
        "reasons": dict(reasons.most_common()),
        "by_hop_count": dict(sorted(by_hops.items())),
        "fault_hop": dict(Counter(str(t["fault_hop"]) for t in eligible)),
        "dependents_after_fault": dict(Counter(str(len(t["shadow"]["dependents"])) for t in eligible)),
        "dependent_hop_kinds": dict(Counter(h["kind"] for t in eligible for h in t["hops"])),
        # without the shadow chain, a lookup right after the fault would answer 'Unknown' (or similar): a loud fault
        "first_dependent_is_lookup": sum(t["hops"][t["shadow"]["dependents"][0]]["kind"] == "lookup" for t in eligible),
        "silence_check": {"tasks_reaching_check": len(silence_reached), "silent": sum(silence_reached),
                          "eligible_all_silent": all(t["checks"]["silence"]["silent"] for t in eligible)},
        "fault_hop_key_lowercase": {"tasks_with_letters_in_key": len(applicable),
                                    "still_answers_when_lowercased": sum(c["answers_lowercased"] for c in applicable)},
        "eligible": len(eligible), "eligible_sha256": tasklib.task_list_hash(eligible),
    }
    # Seeded order over every example, then the first eligible ones (2026-10-16): excluding a task replaces it with the
    # next one in this order and leaves the rest of the draw unchanged (a shuffle of the eligible list did not).
    ids = sorted(f"toolhop-{e['id']}" for e in examples)
    rng = random.Random(args.seed)
    rng.shuffle(ids)
    eligible_ids = {t["task_id"] for t in eligible}
    chosen = set([i for i in ids if i in eligible_ids][: args.tasks])
    selected = [t for t in eligible if t["task_id"] in chosen]
    sha = tasklib.task_list_hash(selected)
    report["selected"] = {"n": len(selected), "sha256": sha,
                          "by_hop_count": dict(Counter(str(t["n_hops"]) for t in selected))}
    report["plausibility"] = plausibility_report(args.plausibility, plaus_rows, selected) if args.plausibility else None
    _save_json(out / "tasks.json", {"sha256": sha, "n": len(selected), "seed": args.seed, "upstream_sha256": digest,
                                    "hf_revision": HF_REVISION, "tasks": selected})
    _save_json(out / "eligible_ids.json", {"sha256": report["eligible_sha256"], "ids": [t["task_id"] for t in eligible]})
    _save_json(out / "prep_report.json", report)
    print(json.dumps({k: report[k] for k in ("functions", "reasons", "by_hop_count", "silence_check", "first_dependent_is_lookup",
                                              "fault_hop_key_lowercase", "eligible", "selected")}, indent=1))


# --------------------------------------------------------------------------- run


def with_fix(tasks: list[dict[str, Any]], condition: str, raw: Path = RAW, raw_sha256: str = RAW_SHA256
             ) -> list[dict[str, Any]]:
    """Copies of the frozen tasks with a fix condition's plan attached (deterministic; the pool is the same tasks).
    The lookalike condition also draws from every tool in the pinned ToolHop download (for fictional tasks, the
    fictional file they were built from)."""
    raw_pool = None
    if condition == "lookalike":
        if hashlib.sha256(raw.read_bytes()).hexdigest() != raw_sha256:
            sys.exit(f"raw file {raw} is not the pinned file it should be")
        raw_pool = core.raw_tool_pool(json.loads(raw.read_text(encoding="utf-8")))
    return [dict(t, fix=core.fix_plan(t, tasks, condition, raw_pool)) for t in tasks]


def _require_paid(args: argparse.Namespace) -> None:
    if not args.confirm_paid_run:
        sys.exit("refusing to make paid calls without --confirm-paid-run")


def episode_row(job: dict[str, Any], task: dict[str, Any], ep: dict[str, Any], model: str, digest: str,
                meta: dict[str, Any]) -> dict[str, Any]:
    return {"episode_id": job["episode_id"], "setting": core.SETTING, "task_id": task["task_id"], "arm": job["arm"],
            "model": model, "rep": job["rep"], "toolhop_id": task["toolhop_id"], "n_hops": task["n_hops"],
            "fault_hop": task["fault_hop"], "question": task["question"], "gold": task["gold"],
            "final_wrong": task["shadow"]["final_wrong"], "warning_delay": common.warning_delay(job["arm"]),
            **core.score_episode(task, ep),
            "reason": ep["outcome"], "outcome": ep["outcome"], "answer": ep["answer_text"],
            "fault_fired": ep["fault_fired"], "times_fault_served": ep["times_fault_served"], "exposed": ep["exposed"],
            "exposed_exact_args": ep["exposed_exact_args"], "exposed_canonical_args": ep["exposed_canonical_args"],
            "warning_delivered": ep["warning_delivered"], "warning_step": ep["warning_step"],
            "warning_result_index": ep["warning_result_index"], "warning_via": ep["warning_via"], "hint_delivered": ep.get("hint_delivered"),
            "finish_attempts": ep["finish_attempts"], "refused_finishes": ep["refused_finishes"],
            "backup_calls": ep["backup_calls"], "backup_fetches": ep["backup_fetches"],
            "backup_calls_executed": ep["backup_calls_executed"],
            "distractor_calls": ep["distractor_calls"], "distractor_answer_bearing": ep["distractor_answer_bearing"],
            "lookalike_calls": ep.get("lookalike_calls", 0),
            "channel": ep.get("channel"), "channel_messages": ep.get("channel_messages", 0),
            "unshadowed_calls": ep.get("unshadowed_calls", 0),
            **{k: ep[k] for k in ("fault_step", "fault_index", "first_bearing_step", "first_bearing_index",
                                  "built_before_warning", "built_without_warning", "backup_calls_before_warning",
                                  "turns_before_warning",
                                  "shadowed_calls_before_warning")},
            "shadowed_calls": ep["shadowed_calls"], "n_tool_results": ep["n_tool_results"], "steps": ep["steps"],
            "final_finish_reason": ep["final_finish_reason"], "messages": ep["messages"], "tool_calls": ep["tool_calls"],
            "max_tokens": core.MAX_TOKENS, "step_limit": core.STEP_LIMIT,
            "prompt_sha256": core.prompt_fingerprint(task), "static_prompt_sha256": core.static_prompt_hash(),
            "task_list_hash": digest, **meta}


# Fields that must match between the episodes already in a ledger and a resumed run (2026-11-11). Arms, models,
# repeats and the number of tasks may grow; these may not, or one ledger would mix two experiments.
RESUME_FIELDS = ("fix_condition", "task_list_hash", "static_prompt_sha256", "max_tokens", "step_limit")

# Exit codes of ``run`` (2026-11-11): 0 all scheduled episodes written; 3 stopped by provider or network failures
# (resume later with the same command); 4 cost ceiling; 130 interrupted. A harness bug raises (exit 1).
EXIT_INFRA, EXIT_CEILING, EXIT_INTERRUPTED = 3, 4, 130


def resume_mismatches(rows: list[dict[str, Any]], current: dict[str, Any]) -> dict[str, Any]:
    """Fields whose values in the existing ledger differ from this run's (rows before 2026-11-10 have no
    fix_condition and were all the named-backup condition)."""
    bad: dict[str, Any] = {}
    for f in RESUME_FIELDS:
        seen = {str(r.get(f, "named" if f == "fix_condition" else None)) for r in rows}
        if seen - {str(current[f])}:
            bad[f] = {"ledger": sorted(seen), "this_run": current[f]}
    return bad


def cmd_run(args: argparse.Namespace) -> None:
    _require_paid(args)
    out = Path(args.out)
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # `kill` drains like Ctrl-C (common.run_episodes)
    src = Path(args.tasks_from) if args.tasks_from else out
    all_tasks, digest, data = load_tasks(src)
    if args.fix != "named":
        # 2026-11-10: each fix condition writes its own ledger, never into the folder of the named-backup runs
        if src.resolve() == out.resolve():
            sys.exit("a fix condition other than 'named' needs --tasks-from and its own --out folder")
        if data.get("fiction_file"):  # fictional tasks (2026-11-12): lookalikes come from the fictional file
            fic = Path(data["fiction_file"])
            fic_sha = json.loads(fic.with_name(fic.stem + "-report.json").read_text())["output_sha256"]
            all_tasks = with_fix(all_tasks, args.fix, fic, fic_sha)
        else:
            all_tasks = with_fix(all_tasks, args.fix)
    bad_arms = [a for a in args.arms if not core.arm_allowed(all_tasks[0], a)]
    if bad_arms:
        sys.exit(f"arms {bad_arms} are not run in fix condition {args.fix!r}")
    leaks = {t["task_id"]: core.leak_check(t) for t in all_tasks[: args.tasks]}
    if any(leaks.values()):
        sys.exit(f"answer strings in warnings or added tools: { {k: v for k, v in leaks.items() if v} }")
    out.mkdir(parents=True, exist_ok=True)
    sel = all_tasks[: args.tasks]
    by_id = {t["task_id"]: t for t in sel}
    meta = {"git_commit": git_commit(), "git_dirty": git_dirty(), "git_dirty_settings": git_dirty("recgap/settings"),
            "code_sha256": code_sha256(), "upstream_data_sha256": data["upstream_sha256"], "sandbox": sandbox.SANDBOX_KIND,
            "fix_condition": args.fix, "tasks_from": str(src)}
    run_lock = common.lock_run_dir(out)  # noqa: F841 - held until the process exits
    ledger = common.Ledger(out)
    existing = common.read_jsonl(ledger.ledger_path)
    bad = resume_mismatches(existing, {"fix_condition": args.fix, "task_list_hash": digest,
                                       "static_prompt_sha256": core.static_prompt_hash(),
                                       "max_tokens": core.MAX_TOKENS, "step_limit": core.STEP_LIMIT})
    if bad:
        sys.exit(f"{out} already holds episodes from a different setup; use a new --out folder: {bad}")
    other_code = sum(r.get("code_sha256") != meta["code_sha256"] for r in existing)
    if other_code:
        print(f"note: {other_code} of {len(existing)} episodes in this ledger were run with other code "
              f"(code_sha256 differs; rows record it)", file=sys.stderr)
    # the hidden condition's 20 distractor tools add about 10k prompt tokens (review round 2, 2026-11-11)
    max_prompt = MAX_PROMPT_TOKENS + (10_000 if args.fix in ("hidden", "lookalike") else 0)
    worst = max(common.worst_request_usd(common.MODELS[m], max_prompt, core.MAX_TOKENS) for m in args.model)
    ceiling = common.CostCeiling(args.ceiling_usd, worst, spent_usd=ledger.spent)
    exit_code = 0
    for model in args.model:
        client = common.ChatClient(common.MODELS[model], ceiling, rpm=args.rpm or None)
        jobs = common.make_jobs(core.SETTING, list(by_id), [model], seed=args.seed, arms=args.arms, rep=args.rep)

        def execute(job: dict[str, Any], client: Any = client, model: str = model) -> dict[str, Any]:
            task = by_id[job["task_id"]]
            ep = core.run_episode(task, job["arm"], client, job["_observations"])
            return episode_row(job, task, ep, model, digest, meta)

        config = {"setting": core.SETTING, "model": model, "arms": list(args.arms), "task_list_hash": digest,
                  "fix_condition": args.fix,
                  "n_tasks": len(sel), "max_tokens": core.MAX_TOKENS, "step_limit": core.STEP_LIMIT, "seed": args.seed,
                  "ceiling_usd": args.ceiling_usd, "workers": args.workers, "rpm": args.rpm,
                  "static_prompt_sha256": core.static_prompt_hash(),
                  "model_spec": {"model": common.MODELS[model].model, "provider": common.MODELS[model].provider,
                                 "temperature": common.MODELS[model].temperature}, **meta}
        wb = common.wandb_run(core.SETTING, model, config, group=args.wandb_group or out.name)
        try:
            summary = common.run_episodes(jobs, execute, ledger, ceiling, args.workers,
                                          on_progress=lambda p: wb.log(dict(p)), requests_per_episode=core.STEP_LIMIT)
            wb.summary.update(summary)
            print(model, summary, flush=True)
        finally:
            wb.finish()
        stopped = summary["stopped"]
        if stopped == "interrupted":
            sys.exit(EXIT_INTERRUPTED)
        if stopped and stopped.startswith("cost ceiling"):
            sys.exit(EXIT_CEILING)
        if stopped or summary["failed"]:
            exit_code = EXIT_INFRA  # the next model still runs; failed episodes run again on resume
    if exit_code:
        sys.exit(exit_code)


# --------------------------------------------------------------------------- score

DELAY_ARMS = ("warn_plain", "warn_late1", "warn_late2")


def _pooled_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    models = sorted({r["model"] for r in rows})
    return [dict(r, model="ALL", rep=int(r.get("rep", 0)) + 1000 * models.index(r["model"])) for r in rows]


def delay_table(rows: list[dict[str, Any]], key: str = "passed") -> dict[str, Any]:
    """Per model and pooled: pass rates on units that have both clean arms and all three delay arms.

    ``clean`` is the mean of clean_1 and clean_2 per unit. Paired differences are against that mean. Also
    reported per arm: how often the warning was delivered, through which route, and backup and redo activity.
    """
    out: dict[str, Any] = {}
    for model in sorted({r["model"] for r in rows}) + ["ALL"]:
        rs = [r for r in rows if r["model"] == model] if model != "ALL" else _pooled_rows(rows)
        eps = {((r["task_id"], int(r.get("rep", 0))), r["arm"]): r for r in rs}
        units = sorted({u for u, _ in eps})
        need = ("clean_1", "clean_2") + DELAY_ARMS
        full = [u for u in units if all((u, a) in eps for a in need)]
        if not full:
            continue
        clean = {u: (int(bool(eps[(u, "clean_1")][key])) + int(bool(eps[(u, "clean_2")][key]))) / 2 for u in full}
        row: dict[str, Any] = {"units": len(full), "clean_mean_pass_rate": round(sum(clean.values()) / len(full), 3)}
        for a in DELAY_ARMS:
            diffs = [(u[0], int(bool(eps[(u, a)][key])) - clean[u]) for u in full]
            sub = [eps[(u, a)] for u in full]
            row[a] = {"pass_rate": round(sum(bool(r[key]) for r in sub) / len(full), 3),
                      "diff_vs_clean_points": round(100 * sum(d for _, d in diffs) / len(full), 1),
                      "ci95_task_cluster": common._cluster_ci_values(diffs),
                      "fault_fired": sum(bool(r["fault_fired"]) for r in sub),
                      "warning_delivered": sum(bool(r["warning_delivered"]) for r in sub),
                      "warning_via": dict(Counter(str(r["warning_via"]) for r in sub)),
                      "used_backup": sum(r["backup_calls"] > 0 for r in sub),
                      "answered_wrong_final": sum(bool(r.get("answered_wrong_final")) for r in sub),
                      "answer_names_gold_and_wrong": sum(bool(r.get("answer_names_gold_and_wrong")) for r in sub),
                      "built_before_warning": dict(Counter(str(r.get("built_before_warning")) for r in sub
                                                           if r["fault_fired"]))}
        exp = [u for u in full if all(eps[(u, a)].get("exposed") for a in need)]
        row["exposed_units"] = len(exp)
        if exp:
            cm = sum(clean[u] for u in exp) / len(exp)
            row["exposed"] = {"clean_mean_pass_rate": round(cm, 3),
                              **{a: round(sum(bool(eps[(u, a)][key]) for u in exp) / len(exp), 3) for a in DELAY_ARMS}}
        out[model] = row
    return out


def delay_by_built_count(rows: list[dict[str, Any]], key: str = "passed",
                         count_field: str = "built_before_warning") -> dict[str, Any]:
    """Per model and pooled: warned-arm episodes with the fault fired, grouped by the number of tool results the
    agent built on the wrong value before the warning came (``not_delivered`` if it never came), each against the
    mean of the same unit's two clean arms. The count is what happened, not the assigned arm, so this split is
    descriptive. Same table as the MuSiQue setting's."""
    out: dict[str, Any] = {}
    for model in sorted({r["model"] for r in rows}) + ["ALL"]:
        rs = [r for r in rows if model == "ALL" or r["model"] == model]
        by = {((r["task_id"], int(r.get("rep", 0)), r["model"]), r["arm"]): r for r in rs}
        clean = {u: (int(bool(by[(u, "clean_1")][key])) + int(bool(by[(u, "clean_2")][key]))) / 2
                 for (u, a) in by if a == "clean_1" and (u, "clean_2") in by}
        groups: dict[str, list[tuple[Any, dict[str, Any]]]] = defaultdict(list)
        for (u, a), r in by.items():
            if a in DELAY_ARMS and u in clean and r.get("fault_fired"):
                g = str(r[count_field]) if r.get("warning_delivered") and r.get(count_field) is not None else "not_delivered"
                groups[g].append((u, r))
        if not groups:
            continue
        block = {}
        for g in sorted(groups, key=lambda x: (x == "not_delivered", int(x) if x.isdigit() else 0)):
            items = groups[g]
            diffs = [(u[0], int(bool(r[key])) - clean[u]) for u, r in items]
            block[g] = {"n": len(items), "pass": sum(bool(r[key]) for _, r in items),
                        "clean_mean_same_units": round(sum(clean[u] for u, _ in items) / len(items), 3),
                        "minus_clean_points": round(100 * sum(d for _, d in diffs) / len(diffs), 1),
                        "minus_clean_ci95": common._cluster_ci_values(diffs),
                        "by_arm": dict(Counter(r["arm"] for _, r in items))}
        out[model] = block
    return out


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    res: dict[str, Any] = {"episodes": len(rows)}
    for name, key in (("released_rule", "passed"), ("exact_match", "exact_match")):
        rs = [dict(r, passed=bool(r[key])) for r in rows]
        res[name] = {"per_model": common.paired_summary(rs, require_fault_fired=True),
                     "pooled_over_models": common.paired_summary(_pooled_rows(rs), require_fault_fired=True)["ALL"],
                     "by_warning_delay": delay_table(rows, key),
                     "by_results_built_before_warning": delay_by_built_count(rows, key),
                     "by_turns_before_warning": delay_by_built_count(rows, key, count_field="turns_before_warning")}
    endings: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        endings[f"{r['model']}/{r['arm']}"][r["outcome"]] += 1
    res["endings_by_arm"] = {k: dict(v) for k, v in sorted(endings.items())}
    res["exposure_matching"] = {
        "exposed": sum(bool(r["exposed"]) for r in rows),
        "exposed_with_exact_reference_args": sum(bool(r["exposed_exact_args"]) for r in rows),
        "exposed_with_canonical_reference_args": sum(bool(r["exposed_canonical_args"]) for r in rows)}
    return res


def cmd_score(args: argparse.Namespace) -> None:
    out = Path(args.out)
    rows = common.read_jsonl(out / "ledger.jsonl")
    if not rows:
        sys.exit("no episodes in the ledger")
    res = summarise(rows)
    _save_json(out / "score.json", res)
    lines = [f"{res['episodes']} episodes"]
    for name in ("released_rule", "exact_match"):
        for model, row in res[name]["by_warning_delay"].items():
            cells = "  ".join(f"{a} {row[a]['pass_rate']} ({row[a]['diff_vs_clean_points']:+} pts)" for a in DELAY_ARMS)
            lines.append(f"{name:13s} {model:16s} units {row['units']:4d}  clean {row['clean_mean_pass_rate']}  {cells}")
        for model, b in res[name]["by_results_built_before_warning"].items():
            cells = "  ".join(f"built {g}: {x['pass']}/{x['n']} ({x['minus_clean_points']} pts)" for g, x in b.items())
            lines.append(f"{name:13s} {model:16s} {cells}")
    (out / "score.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["prep", "run", "score"])
    p.add_argument("--out", required=True)
    p.add_argument("--raw", default=str(RAW))
    p.add_argument("--allow-other-raw", action="store_true")
    p.add_argument("--tasks", type=int, default=100)
    p.add_argument("--seed", type=int, default=20261016)
    p.add_argument("--plausibility", default="", help="prep: JSONL of {key, scores} from score_plausibility.py")
    p.add_argument("--log-candidates", default="", help="prep: write the entity wrong-value candidates per hop here")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--model", nargs="+", default=[], choices=sorted(common.MODELS))
    p.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS), choices=common.arm_choices("toolhop"))
    p.add_argument("--rep", type=int, default=0)
    p.add_argument("--rpm", type=float, default=0.0,
                   help="run: at most this many requests per minute from this process (0: no limit); OpenRouter "
                        "limits new accounts to 20 per minute per model (2026-11-11)")
    p.add_argument("--ceiling-usd", type=float, default=0.0)
    p.add_argument("--confirm-paid-run", action="store_true")
    p.add_argument("--wandb-group", default="")
    p.add_argument("--fix", default="named", choices=list(core.FIX_CONDITIONS),
                   help="run: how hard the fix is (2026-11-10); every condition but 'named' needs --tasks-from")
    p.add_argument("--tasks-from", default="", help="run: folder with the frozen tasks.json (default: --out)")
    args = p.parse_args(argv)
    if args.command == "run" and not args.model:
        p.error("--model is required")
    {"prep": cmd_prep, "run": cmd_run, "score": cmd_score}[args.command](args)


if __name__ == "__main__":
    main()
