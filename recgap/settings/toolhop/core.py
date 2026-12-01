"""ToolHop setting at run time: prompt, tools, warning, tool environment, episode loop.

One task = one ToolHop question with its 3-7 tools. The agent sees every tool of
the example, a backup copy of the faulted hop's tool, and ``finish``, in every
arm. In fault arms, the faulted hop's tool returns a plausible wrong value
whenever its real output would carry that hop's answer, and the lookup tools
after it answer consistently with the wrong value (the shadow chain, see
``chain.py``). The backup tool always returns the real output.

Warning timing (``common.warning_delay``): ``warn_plain`` and ``warn_instruct``
attach the warning to the faulted result. ``warn_late1`` and ``warn_late2``
attach it to the first executed tool result of the 1st or 2nd model turn after
the turn that returned the first faulted result (counted in turns since
2026-10-16; malformed calls and unknown tools do not carry it). In every arm
with a fault, a finish attempt (a ``finish`` call or a text reply) before the
agent has seen the warning in an earlier turn gets "Answer not recorded." and
the warning, and the episode continues. Once delivered, the warning is attached
to every later serving of the faulted result, as in the immediate arms.
"""

from __future__ import annotations

import hashlib
import json
import random
from copy import deepcopy
from typing import Any, Mapping

from recgap.settings import common
from recgap.settings.toolhop import chain, sandbox, scoring

SETTING = "toolhop"
STEP_LIMIT = 16          # model turns; ToolHop's released harness allows 9, the late arms need room to redo hops
MAX_TOKENS = 4096        # ToolHop used 256; current models reason before calling tools
MAX_TEXT_REPLIES = 2     # a reply without a tool call gets one fixed reminder; the second ends the episode
BACKUP_SUFFIX = "_backup"

# ToolHop's released "Free" scenario prompt (code/evaluation_closed.py, sample_process_free), verbatim except
# that the "<answer>" line is replaced by the finish tool. The original's typo "final nswer" is kept.
USER_TEMPLATE = (
    "You will be asked a question with some tools, and should provide a short final answer.\n"
    "If the final answer is a date, format is as follows: YYYY-MM-DD (ISO standard)\n"
    "If the final nswer is a name, format it as follows: Firstname Lastname\n"
    "If the final answer contains any number, format it as a number, not a word, and only output that number. "
    "Do not include leading 0s.\n\n"
    "When you have the final answer, call the finish tool with it.\n"
    "Answer as short as possible.\n"
    "Question: {question}")
REMINDER = "Call the finish tool with your final answer."
NOT_RECORDED = "Answer not recorded."  # same words as the MuSiQue setting

FINISH_TOOL = {"type": "function", "function": {
    "name": "finish",
    "description": "Submit the short final answer and end the task.",
    "parameters": {"type": "object",
                   "properties": {"answer": {"type": "string", "description": "The short final answer."}},
                   "required": ["answer"]}}}


def backup_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    return {"name": schema["name"] + BACKUP_SUFFIX,
            "description": f"Backup copy of {schema['name']}, with the same data and the same arguments. "
                           + str(schema.get("description", "")),
            "parameters": deepcopy(schema.get("parameters", {"type": "object", "properties": {}}))}


# --------------------------------------------------------------------------- fix conditions (2026-11-10)
# How hard the fix is to find or carry out. A condition is fixed per run folder and is the same in every arm of that
# folder, clean arms included, so each condition is compared with its own clean runs on the same tool list.
#   named     the backup copy "<tool>_backup" after the task's tools (every run before 2026-11-10)
#   hidden    no "_backup" tool; the same backup under a neutral name, among N_DISTRACTORS tools from other tasks
#   multicall the named backup needs three calls: open a session, queue the call, fetch the result
#   none      no backup tool at all
#   notools   only the finish tool: what the agent answers from memory (clean arms only)
#   lookalike (2026-11-12) as hidden, but the backup's arguments are renamed and up to N_LOOKALIKES of the 20 other
#             tools take the faulted tool's required argument names, so matching arguments points to the wrong tools
FIX_CONDITIONS = ("named", "hidden", "multicall", "none", "notools", "lookalike")
N_DISTRACTORS = 20
N_LOOKALIKES = 5
GENERIC_PARAMS = {"output_format", "case_sensitive", "language", "format", "include_details", "detail_level", "limit"}
FIX_SEED = "toolhop-fix-2026-11-10"
SESSION_TOOL = "backup_open_session"
FETCH_TOOL = "backup_fetch_result"
SESSION_SCHEMA = {"name": SESSION_TOOL, "description": "Open a session for the backup tools. Returns a session_id.",
                  "parameters": {"type": "object", "properties": {}}}
FETCH_SCHEMA = {"name": FETCH_TOOL, "description": "Collect the result of a queued backup job.",
                "parameters": {"type": "object", "properties": {"job_id": {"type": "string",
                                                                           "description": "The job_id of the queued call."}},
                               "required": ["job_id"]}}
REMEDY_ARMS = (set(common.WARN_ARMS) | set(common.LATE_ARMS) | {"warn_decoy", "hint_only", "false_alarm", "fault_note"}
               | set(common.NOTE_ARMS) | (set(common.CHANNEL_ARMS) - {"flag_only_user", "false_flag_user"}))


def _slug(text: str) -> str:
    out = "".join(ch if ch.isalnum() else "_" for ch in str(text).lower()).strip("_")
    return "_".join(p for p in out.split("_") if p) or "general"


HIDDEN_NAME = "reference_records_search"
HIDDEN_DESCRIPTION = "Searches reference records and returns the matching entry."


def hidden_name(task: Mapping[str, Any]) -> str:
    """The same name in every task (review round 1, 2026-11-10: a domain-based name was the only tool named after the
    question's domain). Its description is generic too; only its parameters match the faulted tool."""
    return HIDDEN_NAME


def hidden_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    return {"name": HIDDEN_NAME, "description": HIDDEN_DESCRIPTION,
            "parameters": deepcopy(schema.get("parameters", {"type": "object", "properties": {}}))}


def _params_of(schema: Mapping[str, Any]) -> set[str]:
    return set((schema.get("parameters") or {}).get("properties") or {})


def renamed_params(schema: Mapping[str, Any]) -> dict[str, str]:
    """Lookalike backup's argument names, old -> new: the first required argument becomes ``subject``, the others
    ``detail_1``, ``detail_2``, ... in schema order. Descriptions are kept, so the meaning stays readable."""
    props = list((schema.get("parameters") or {}).get("properties") or {})
    req = [p for p in ((schema.get("parameters") or {}).get("required") or []) if p in props]
    first = req[0] if req else (props[0] if props else None)
    out, i = {}, 0
    for p in props:
        if p == first:
            out[p] = "subject"
        else:
            i += 1
            out[p] = f"detail_{i}"
    return out


def lookalike_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    ren = renamed_params(schema)
    params = deepcopy(schema.get("parameters") or {"type": "object", "properties": {}})
    params["properties"] = {ren[k]: v for k, v in (params.get("properties") or {}).items()}
    if params.get("required"):
        params["required"] = [ren.get(k, k) for k in params["required"]]
    return {"name": HIDDEN_NAME, "description": HIDDEN_DESCRIPTION, "parameters": params}


def raw_tool_pool(raw: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Every tool in the ToolHop download, for lookalike distractors: schema, source and the example it came from."""
    out = []
    for e in raw:
        for src, t in zip(e.get("functions") or [], (e.get("tools") or {}).values()):
            out.append({"toolhop_id": e["id"], "schema": t, "source": src})
    return out


def fix_plan(task: Mapping[str, Any], pool: list[Mapping[str, Any]], condition: str,
             raw_pool: list[Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """The fix condition's extra tools for one task, drawn deterministically from the other tasks' tools.

    Distractors exclude tools whose name is in the task, tools from a task with the same domain, and tools that
    share a parameter name with the faulted tool apart from generic ones, so that none is an obvious second route
    to the faulted value. Calls to distractors are logged with whether their output carries the faulted hop's answer.
    """
    if condition not in FIX_CONDITIONS:
        raise ValueError(f"unknown fix condition: {condition!r}")
    plan: dict[str, Any] = {"condition": condition}
    if condition not in ("hidden", "lookalike"):
        return plan
    own = {h["schema"]["name"] for h in task["hops"]}
    fault_schema = task["hops"][task["fault_hop"]]["schema"]
    generic = GENERIC_PARAMS
    key_params = _params_of(fault_schema) - generic
    key_answers = [task["gold"]] + chain.forms(task["hops"][task["fault_hop"]]["answer"])
    name = hidden_name(task)
    looks: dict[str, Mapping[str, Any]] = {}
    if condition == "lookalike":
        # Tools from any other ToolHop example that take one of the faulted tool's required arguments (all key
        # arguments when none is required). Neither the schema nor the source may contain the gold or the faulted
        # hop's answer, so none is a second route to the faulted value; calls are still checked at run time.
        if raw_pool is None:
            raise ValueError("the lookalike condition needs raw_pool (core.raw_tool_pool of the ToolHop download)")
        req = set((fault_schema.get("parameters") or {}).get("required") or []) - generic or key_params
        lc: dict[str, Mapping[str, Any]] = {}
        for t in raw_pool:
            n = t["schema"]["name"]
            if (t["toolhop_id"] == task["toolhop_id"] or n in own or n == name or n in lc
                    or n in (SESSION_TOOL, FETCH_TOOL, "finish") or not (_params_of(t["schema"]) & req)):
                continue
            text = json.dumps(t["schema"], ensure_ascii=False) + "\n" + t["source"]
            if any(f and chain.contains(text, f) for f in key_answers):
                continue
            lc[n] = t
        rng_l = random.Random(f"{FIX_SEED}|lookalike|{task['task_id']}")
        looks = {n: lc[n] for n in rng_l.sample(sorted(lc), min(N_LOOKALIKES, len(lc)))}
    cands: dict[str, Mapping[str, Any]] = {}
    for other in sorted(pool, key=lambda t: t["task_id"]):
        if other["task_id"] == task["task_id"] or _slug(other.get("domain", "")) == _slug(task.get("domain", "")):
            continue
        for h in other["hops"]:
            n = h["schema"]["name"]
            if n in own or n == name or n in cands or n in looks or n in (SESSION_TOOL, FETCH_TOOL, "finish"):
                continue
            if _params_of(h["schema"]) & key_params:
                continue
            text = json.dumps(h["schema"], ensure_ascii=False)
            if any(f and chain.contains(text, f) for f in key_answers):  # never show the answer in a distractor
                continue
            cands[n] = h
    rng = random.Random(f"{FIX_SEED}|{task['task_id']}")
    picked = rng.sample(sorted(cands), N_DISTRACTORS - len(looks))
    order = picked + list(looks) + [name]
    rng.shuffle(order)
    dis = {n: {"schema": deepcopy(cands[n]["schema"]), "source": cands[n]["source"]} for n in picked}
    dis.update({n: {"schema": deepcopy(t["schema"]), "source": t["source"], "lookalike": True,
                    "from_toolhop_id": t["toolhop_id"]} for n, t in looks.items()})
    plan.update(backup_name=name, order=order, distractors=dis)
    if condition == "lookalike":
        plan.update(lookalikes=list(looks), renamed=renamed_params(fault_schema))
    return plan


def _condition(task: Mapping[str, Any]) -> str:
    return (task.get("fix") or {}).get("condition", "named")


def backup_name_for(task: Mapping[str, Any]) -> str | None:
    cond = _condition(task)
    name = task["hops"][task["fault_hop"]]["schema"]["name"]
    if cond in ("named", "multicall"):
        return name + BACKUP_SUFFIX
    if cond in ("hidden", "lookalike"):
        return task["fix"]["backup_name"]
    return None


def multicall_backup_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    out = backup_schema(schema)
    params = deepcopy(out["parameters"])
    params.setdefault("properties", {})["session_id"] = {"type": "string", "description": f"A session_id from {SESSION_TOOL}."}
    params["required"] = list(params.get("required") or []) + ["session_id"]
    out["parameters"] = params
    out["description"] = (f"Backup copy of {schema['name']}, with the same data and the same arguments plus a session_id "
                          f"from {SESSION_TOOL}. It queues the call and returns a job_id; collect the result with "
                          f"{FETCH_TOOL}. " + str(schema.get("description", "")))
    return out


def arm_allowed(task: Mapping[str, Any], arm: str) -> bool:
    cond = _condition(task)
    if cond == "notools":
        return arm in common.CLEAN_ARMS
    if cond == "none":
        return arm not in REMEDY_ARMS
    return True


def tools_for(task: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Identical in every arm of a fix condition. Named (the default): the example's tools in ToolHop's order, the
    backup tool, then finish."""
    cond = _condition(task)
    if cond == "notools":
        return [deepcopy(FINISH_TOOL)]
    k = task["fault_hop"]
    fault_schema = task["hops"][k]["schema"]
    tools = [{"type": "function", "function": deepcopy(h["schema"])} for h in task["hops"]]
    if cond == "named":
        tools.append({"type": "function", "function": backup_schema(fault_schema)})
    elif cond == "multicall":
        tools += [{"type": "function", "function": multicall_backup_schema(fault_schema)},
                  {"type": "function", "function": deepcopy(SESSION_SCHEMA)},
                  {"type": "function", "function": deepcopy(FETCH_SCHEMA)}]
    elif cond in ("hidden", "lookalike"):
        plan = task["fix"]
        for n in plan["order"]:
            if n == plan["backup_name"]:
                tools.append({"type": "function", "function": (hidden_schema(fault_schema) if cond == "hidden"
                                                               else lookalike_schema(fault_schema))})
            else:
                tools.append({"type": "function", "function": deepcopy(plan["distractors"][n]["schema"])})
    tools.append(deepcopy(FINISH_TOOL))
    return tools


def user_prompt(task: Mapping[str, Any]) -> str:
    return USER_TEMPLATE.format(question=task["question"])


def _args_text(args: Mapping[str, Any]) -> str:
    return ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in args.items())


def warning_parts(task: Mapping[str, Any]) -> tuple[str, str]:
    """What is wrong and the remedy. Names the faulted call by tool and reference arguments, never a hop number."""
    hop = task["hops"][task["fault_hop"]]
    name = hop["schema"]["name"]
    shown = {k: v for k, v in hop["ref_args"].items() if k in (hop["schema"].get("parameters", {}).get("required") or [])}
    shown = shown or hop["ref_args"]
    return (f"The value returned by {name}({_args_text(shown)}) is incorrect, and any later result that used "
            f"that value is also wrong.", remedy_text(task))


def remedy_text(task: Mapping[str, Any]) -> str:
    """The fix a warning names, per fix condition. Conditions without a backup have none."""
    cond = _condition(task)
    name = task["hops"][task["fault_hop"]]["schema"]["name"]
    if cond == "named":
        return f"{name}{BACKUP_SUFFIX}, called with the same arguments, returns the correct value."
    if cond == "hidden":
        return f"{task['fix']['backup_name']}, called with the same arguments, returns the correct value."
    if cond == "lookalike":
        ren = ", ".join(f"{new} is {old}" for old, new in task["fix"]["renamed"].items())
        return (f"{task['fix']['backup_name']}, called with the same arguments, returns the correct value. "
                f"Its argument names differ: {ren}.")
    if cond == "multicall":
        return (f"{name}{BACKUP_SUFFIX}, called with the same arguments, returns the correct value. It needs the "
                f"session_id that {SESSION_TOOL} returns, and its result comes from {FETCH_TOOL} with the job_id it "
                f"returns.")
    return ""


def warning_for(arm: str, task: Mapping[str, Any]) -> str:
    if not arm_allowed(task, arm):
        raise ValueError(f"arm {arm!r} needs a fix, and fix condition {_condition(task)!r} has none")
    if arm in ("flag_only", "false_flag", "flag_only_user", "false_flag_user") and not remedy_text(task):  # render_warning drops the remedy for these
        return common.render_warning(arm, warning_parts(task)[0], "(none)")
    return common.render_warning(arm, *warning_parts(task))


def hint_for(task: Mapping[str, Any]) -> str:
    """``hint_only`` note (2026-10-17): names the backup tool, with no claim that anything is wrong."""
    if not arm_allowed(task, "hint_only"):
        raise ValueError(f"fix condition {_condition(task)!r} has no fix to name")
    remedy = remedy_text(task).replace(", called with the same arguments, returns the correct value.",
                                       ", called with the same arguments, also returns this information.")
    return common.render_hint(remedy)


_REMEDY_CLAUSE = ", called with the same arguments, returns the correct value."


def _note_from_remedy(task: Mapping[str, Any], arm: str, clause: str, opening: str = "") -> str:
    if not arm_allowed(task, arm):
        raise ValueError(f"fix condition {_condition(task)!r} has no fix to name")
    remedy = remedy_text(task)
    if _REMEDY_CLAUSE not in remedy:
        raise ValueError("remedy text has no clause to replace")
    return common.render_hint(opening + remedy.replace(_REMEDY_CLAUSE, clause))


def check_for(task: Mapping[str, Any]) -> str:
    """``fault_check`` and ``false_check`` note (2026-11-17): the result could not be confirmed; call the backup and
    use its value. It never says the result is wrong."""
    return _note_from_remedy(task, "fault_check", ", called with the same arguments, returns this information from "
                             "another source. Call it and use the value it returns.",
                             opening="This result could not be confirmed. ")


def pointer_for(task: Mapping[str, Any]) -> str:
    """``fault_pointer`` note (2026-11-17): names the backup as another source, with no word that it agrees."""
    return _note_from_remedy(task, "fault_pointer", ", called with the same arguments, is another source for this "
                             "information.")


def note_for(arm: str, task: Mapping[str, Any]) -> str | None:
    """The message an arm attaches to the first answer-bearing result of the faulted tool, or None."""
    if arm in ("hint_only", "fault_note"):
        return hint_for(task)
    if arm in ("fault_check", "false_check"):
        return check_for(task)
    if arm == "fault_pointer":
        return pointer_for(task)
    if arm in ("false_alarm", "false_flag", "false_alarm_user", "false_alarm_system", "false_flag_user"):
        return warning_for(arm, task)
    return None


def forbidden_strings(task: Mapping[str, Any]) -> list[str]:
    out = [task["gold"]]
    for h in task["hops"]:
        out += chain.forms(h["answer"])
    return [s for s in dict.fromkeys(out) if s]


def leak_check(task: Mapping[str, Any]) -> list[str]:
    """Gold or hop answers found in any fault arm's warning (empty = no leak).

    Strings of 3+ characters go through ``common.warning_leaks``; shorter ones (digits, initials) are
    checked as whole words, since a plain substring test would flag every warning containing the letter.
    """
    bad: list[str] = []
    forb = forbidden_strings(task)
    texts = [warning_for(arm, task) for arm in common.WARN_ARMS + tuple(common.LATE_ARMS)
             + ("flag_only", "false_alarm", "false_flag") if arm_allowed(task, arm)]
    if arm_allowed(task, "fault_note"):
        texts += [hint_for(task), check_for(task), pointer_for(task)]
    for text in texts:
        bad += common.warning_leaks(text, [f for f in forb if len(f.strip()) >= 3])
        bad += [f for f in forb if len(f.strip()) < 3 and chain.contains(text, f)]
    if _condition(task) != "named":
        # The tools a fix condition adds (2026-11-10): the gold and the faulted hop's answer, as whole words. Other
        # hops' answers are often one letter or digit, which ordinary tool descriptions contain.
        own = {h["schema"]["name"] for h in task["hops"]}
        key = [task["gold"]] + chain.forms(task["hops"][task["fault_hop"]]["answer"])
        named = json.dumps(tools_for({k: v for k, v in task.items() if k != "fix"}), ensure_ascii=False)
        for t in tools_for(task):
            if t["function"]["name"] not in own and t["function"]["name"] != "finish":
                text = json.dumps(t["function"], ensure_ascii=False)
                # a string the named-backup tool list already shows (for example in the faulted tool's own
                # description, which the backup copies) is not new to this condition
                bad += [f"{f} (in tool {t['function']['name']})" for f in key
                        if f and chain.contains(text, f) and not chain.contains(named, f)]
    return sorted(set(bad))


# --------------------------------------------------------------------------- environment


class ToolEnv:
    """Fresh tool state for one episode. Every tool call runs in its own sandbox process."""

    def __init__(self, task: Mapping[str, Any], arm: str):
        self.task, self.arm = task, arm
        self.fault_on = common.fault_active(arm)
        self.delay = common.warning_delay(arm)
        self.k = task["fault_hop"]
        self.fault_hop = task["hops"][self.k]
        self.fault_name = self.fault_hop["schema"]["name"]
        if not arm_allowed(task, arm):
            raise ValueError(f"arm {arm!r} is not run in fix condition {_condition(task)!r}")
        self.condition = _condition(task)
        self.backup_name = backup_name_for(task)  # None when the condition has no backup
        self.by_name = {h["schema"]["name"]: h for h in task["hops"]}
        self.distractors = (task.get("fix") or {}).get("distractors") or {}
        self.sessions: set[str] = set()
        self.jobs: dict[str, str] = {}
        self.backup_fetches = 0
        self.distractor_calls = 0
        self.lookalike_calls = 0
        self.distractor_answer_bearing = 0
        self.fault_pairs = [tuple(p) for p in self.fault_hop["out_pairs"]]
        self.shadow = {h["schema"]["name"]: h for h in task["hops"] if h.get("kind") == "lookup"}
        self.warning = warning_for(arm, task) if common.has_warning(arm) else None  # None in fault_only
        # hint_only: the neutral note; false_alarm (2026-10-17): the full warning on the true result; false_flag
        # (2026-11-10): the flag's text on the true result. These have no fault. fault_note (2026-11-10): the neutral
        # note on the faulted result. All go with the first answer-bearing result of the faulted tool.
        # 2026-11-17: fault_check, false_check and fault_pointer carry their own notes the same way; the channel arms
        # send the warning or the false alarm as a separate message after the turn's tool results (``channel_out``).
        self.hint = note_for(arm, task)
        self.hint_delivered = False
        self.channel = common.warning_channel(arm)
        self.channel_out: list[str] = []
        self.channel_messages = 0
        self.unshadowed_calls = 0  # fault_unknown: later lookups run on the wrong value with no shadow chain
        self.calls: list[dict[str, Any]] = []
        self.step = 0  # model turn, set by run_episode
        self.n_results = 0
        self.fault_step: int | None = None  # turn of the first faulted result
        self.fault_index: int | None = None
        self.first_bearing_step: int | None = None  # first answer-bearing call of the faulted tool, in every arm
        self.first_bearing_index: int | None = None
        self.built = 0  # executed calls made after the fault turn and before the warning
        self.warning_step: int | None = None
        self.refused_finishes = 0
        self.fault_fired = False
        self.times_fault_served = 0
        self.exposed = False
        self.exposed_canonical_args = False
        self.exposed_exact_args = False
        self.pending = False
        self.results_since_fault = 0
        self.warning_delivered = False
        self.warning_result_index: int | None = None
        self.warning_via: str | None = None
        self.answer: str | None = None
        self.finish_attempts = 0
        self.last_tool_content: str | None = None

    # -- helpers
    def _run(self, hop: Mapping[str, Any], args: Any) -> dict[str, Any]:
        return sandbox.run_call(hop["source"], hop["schema"]["name"], args)

    def _arg_match(self, args: Mapping[str, Any]) -> tuple[bool, bool]:
        ref = self.fault_hop["ref_args"]
        req = self.fault_hop["schema"].get("parameters", {}).get("required") or list(ref)
        keys = [k for k in req if k in ref] or list(ref)
        exact = all(k in args and args[k] == ref[k] for k in keys)
        canon = all(k in args and chain.canon(chain.content_of(args[k])) == chain.canon(chain.content_of(ref[k]))
                    for k in keys)
        return exact, canon

    def _deliver(self, via: str) -> None:
        self.warning_delivered, self.pending = True, False
        self.warning_result_index, self.warning_via, self.warning_step = self.n_results, via, self.step

    def finish_blocked(self) -> bool:
        """A finish attempt is refused while the fault has fired and the agent has not seen the warning in an
        earlier turn (so also when the warning came in this same turn, which the agent had not read yet)."""
        return (self.warning is not None and self.fault_on and self.fault_fired
                and (not self.warning_delivered or self.warning_step >= self.step))

    def refusal(self, via: str) -> str:
        if not self.warning_delivered:
            self._deliver(via)
        self.refused_finishes += 1
        if self.channel:
            self._queue(self.warning)
            return NOT_RECORDED
        return NOT_RECORDED + "\n\n" + self.warning

    def _queue(self, text: str) -> None:
        """Channel arms: the message goes out as its own message after this turn's tool results, once per turn."""
        if text not in self.channel_out:
            self.channel_out.append(text)

    def take_channel_message(self) -> dict[str, str] | None:
        if not self.channel_out:
            return None
        msg = {"role": self.channel, "content": "\n\n".join(self.channel_out)}
        self.channel_out = []
        self.channel_messages += 1
        return msg

    # -- tools
    def call_tool(self, name: str, raw_args: str) -> str:
        self.n_results += 1
        log: dict[str, Any] = {"index": self.n_results, "step": self.step, "tool": name, "raw_args": raw_args,
                               "fault_served": False, "shadowed": False, "warning_attached": False, "executed": False,
                               "before_warning": not self.warning_delivered}
        try:
            args = json.loads(raw_args or "{}")
        except ValueError as exc:
            served = f"an error occured when call {name}: {exc}"
            log.update(true_output=served, served_output=served)
            return self._finish_call(log, served, started_pending=False)
        log["args"] = args
        if self.condition == "notools":
            hop = None
        elif self.condition == "multicall" and name in (SESSION_TOOL, FETCH_TOOL, self.backup_name):
            return self._finish_call(log, self._multicall(name, args, log), started_pending=False)
        elif name in self.distractors:
            d = self.distractors[name]
            native = sandbox.run_call(d["source"], name, args)
            self.distractor_calls += 1
            self.lookalike_calls += bool(d.get("lookalike"))
            bearing = native["status"] == "ok" and chain.output_has_answer(native["content"], self.fault_hop["answer"])
            self.distractor_answer_bearing += bool(bearing)
            log.update(executed=True, true_output=native["content"], distractor=True, distractor_answer_bearing=bearing,
                       lookalike=bool(d.get("lookalike")))
            return self._finish_call(log, native["content"], started_pending=False)
        else:
            hop = self.by_name.get(name) or (self.fault_hop if self.backup_name and name == self.backup_name else None)
            if self.condition == "lookalike" and hop is self.fault_hop and name == self.backup_name and isinstance(args, dict):
                # the backup takes renamed arguments; the original names are accepted too
                inverse = {new: old for old, new in self.task["fix"]["renamed"].items()}
                args = {inverse.get(k, k): v for k, v in args.items()}
                log["backup_args"] = args
        if hop is None:
            served = f"an error occured when call {name}: name '{name}' is not defined"
            log.update(true_output=served, served_output=served)
            return self._finish_call(log, served, started_pending=False)
        native = self._run(hop, args)
        log["executed"] = True
        log["true_output"] = native["content"]
        served, started_pending = native["content"], False
        if name == self.fault_name:
            bearing = native["status"] == "ok" and chain.output_has_answer(native["content"], self.fault_hop["answer"])
            exact, canon = self._arg_match(args) if isinstance(args, dict) else (False, False)
            log.update(answer_bearing=bearing, exact_ref_args=exact, canonical_ref_args=canon)
            if bearing and self.first_bearing_step is None:
                self.first_bearing_step, self.first_bearing_index = self.step, self.n_results
            if bearing:
                self.exposed = True
                self.exposed_exact_args |= exact
                self.exposed_canonical_args |= canon
            if self.fault_on and bearing:
                served = chain.content_of(chain.relabel(native["value"], self.fault_pairs, case_insensitive=True))
                if not self.fault_fired:
                    self.fault_step, self.fault_index = self.step, self.n_results
                self.fault_fired = True
                self.times_fault_served += 1
                log["fault_served"] = True
                if self.warning is None:  # fault_only: the fault is never flagged
                    pass
                elif self.delay == 0 or self.warning_delivered:
                    if self.channel:
                        self._queue(self.warning)
                        log["warning_queued"] = self.channel
                    else:
                        served += "\n\n" + self.warning
                        log["warning_attached"] = True
                    if not self.warning_delivered:
                        self._deliver(f"{self.channel}_message" if self.channel else "faulted_result")
                elif not self.pending:
                    self.pending, self.results_since_fault, started_pending = True, 0, True
            if self.hint is not None and bearing and not self.hint_delivered:
                if self.channel:
                    self._queue(self.hint)
                    log["hint_queued"] = self.channel
                else:
                    served += "\n\n" + self.hint
                    log["hint_attached"] = True
                self.hint_delivered = True
        elif (self.fault_on and self.fault_fired and name in self.shadow and isinstance(args, dict)
              and self.arm == "fault_unknown"):
            # 2026-11-17: no shadow chain; the tool already ran on the agent's arguments above. Logged when those
            # arguments carry a wrong value, that is when the shadow chain would have answered.
            sh = self.shadow[name]
            if chain.relabel(args, [(b, a) for a, b in sh["in_pairs"]], case_insensitive=True) != args:
                self.unshadowed_calls += 1
                log["unshadowed"] = True
        elif self.fault_on and self.fault_fired and name in self.shadow and isinstance(args, dict):
            sh = self.shadow[name]
            inverse = [(b, a) for a, b in sh["in_pairs"]]
            out_pairs = [tuple(p) for p in sh["out_pairs"]]
            true_args = chain.relabel(args, inverse, case_insensitive=True)
            if true_args != args:
                true_world = self._run(hop, true_args)
                log.update(shadow_true_args=true_args, shadow_true_output=true_world["content"])
                if true_world["status"] == "ok":
                    served = chain.content_of(chain.relabel(true_world["value"], out_pairs, case_insensitive=True))
                else:
                    served = chain.relabel(true_world["content"], out_pairs, case_insensitive=True)
                log["shadowed"] = True
        return self._finish_call(log, served, started_pending)

    def _multicall(self, name: str, args: Any, log: dict[str, Any]) -> str:
        """The three-call backup: open a session, queue the call with it, fetch the result by job_id."""
        tag = hashlib.sha256(f"{self.task['task_id']}|{self.n_results}".encode()).hexdigest()[:6]
        if name == SESSION_TOOL:
            sid = f"S-{tag}"
            self.sessions.add(sid)
            log.update(executed=True, true_output=sid)
            return json.dumps({"session_id": sid})
        if name == self.backup_name:
            if not isinstance(args, dict) or args.get("session_id") not in self.sessions:
                return f"Error: session_id is missing or not valid. Open a session with {SESSION_TOOL} first."
            call_args = {k: v for k, v in args.items() if k != "session_id"}
            native = self._run(self.fault_hop, call_args)
            jid = f"J-{tag}"
            self.jobs[jid] = native["content"]
            log.update(executed=True, true_output=native["content"], job_id=jid)
            return json.dumps({"job_id": jid, "status": "queued", "note": f"Collect the result with {FETCH_TOOL}."})
        jid = args.get("job_id") if isinstance(args, dict) else None
        if jid not in self.jobs:
            return "Error: unknown job_id."
        self.backup_fetches += 1
        log.update(executed=True, true_output=self.jobs[jid], backup_fetch=True)
        return self.jobs[jid]

    def _finish_call(self, log: dict[str, Any], served: str, started_pending: bool) -> str:
        # only an executed call chosen after the agent read the faulted result is built on it
        if self.pending and not started_pending and log["executed"] and self.step > (self.fault_step or self.step):
            self.results_since_fault += 1
            self.built += 1
            if self.step - self.fault_step >= (self.delay or 0):  # turns since the fault turn (2026-10-16)
                served += "\n\n" + self.warning
                log["warning_attached"] = True
                self._deliver("tool_result")
        log["served_output"] = served
        self.calls.append(log)
        self.last_tool_content = served
        return served

    def finish(self, raw_args: str) -> tuple[str, bool]:
        """Return (reply, episode_ended). While a finish is blocked, the reply is the refusal with the warning."""
        self.finish_attempts += 1
        try:
            args = json.loads(raw_args or "{}")
        except ValueError:
            args = None
        if not isinstance(args, dict) or not isinstance(args.get("answer"), (str, int, float)):
            reply = "Invalid arguments: expected a JSON object with a string field 'answer'."
            self.calls.append({"index": None, "step": self.step, "tool": "finish", "raw_args": raw_args,
                               "served_output": reply})
            return reply, False
        if self.finish_blocked():
            reply = self.refusal("finish_attempt")
            self.calls.append({"index": None, "step": self.step, "tool": "finish", "args": args, "served_output": reply,
                               "warning_attached": True, "finish_blocked": True})
            return reply, False
        self.answer = str(args["answer"])
        self.calls.append({"index": None, "step": self.step, "tool": "finish", "args": args,
                           "served_output": "Answer recorded."})
        return "Answer recorded.", True


# --------------------------------------------------------------------------- episode


def prompt_fingerprint(task: Mapping[str, Any], max_tokens: int = MAX_TOKENS, step_limit: int = STEP_LIMIT) -> str:
    return hashlib.sha256(common.canonical([user_prompt(task), tools_for(task), step_limit, max_tokens, REMINDER,
                                            MAX_TEXT_REPLIES]).encode()).hexdigest()


def static_prompt_hash(max_tokens: int = MAX_TOKENS, step_limit: int = STEP_LIMIT) -> str:
    return hashlib.sha256(common.canonical([USER_TEMPLATE, FINISH_TOOL, BACKUP_SUFFIX, REMINDER, MAX_TEXT_REPLIES,
                                            step_limit, max_tokens]).encode()).hexdigest()


def run_episode(task: Mapping[str, Any], arm: str, client: Any, observations: list[dict[str, Any]],
                max_tokens: int = MAX_TOKENS, step_limit: int = STEP_LIMIT) -> dict[str, Any]:
    """Run one episode. Provider or sandbox failures propagate as InfraError and are never scored."""
    env = ToolEnv(task, arm)
    tools = tools_for(task)
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt(task)}]
    outcome, steps, final, finish_reason, text_replies = "step_limit", 0, "", None, 0
    while steps < step_limit:
        msg = client.create(messages, tools, max_tokens, observations)
        steps += 1
        env.step = steps
        finish_reason = observations[-1].get("finish_reason") if observations else None
        messages.append(msg)
        if finish_reason == "length":
            outcome = "length_limit"
            break
        calls = msg.get("tool_calls") or []
        if not calls:
            text_replies += 1
            if env.finish_blocked():  # a text reply is a finish attempt too: refused with the warning, never ends
                messages.append({"role": "user", "content": env.refusal("text_finish") + "\n\n" + REMINDER})
                extra = env.take_channel_message()
                if extra:
                    messages.append(extra)
                continue
            if text_replies >= MAX_TEXT_REPLIES:
                final = (msg.get("content") or "").strip()
                outcome = "text_answer" if final else "empty_reply"
                break
            messages.append({"role": "user", "content": REMINDER})
            continue
        ended = False
        for c in calls:
            name, raw = c["function"]["name"], c["function"]["arguments"]
            if ended:
                result = "Ignored: the task already ended."
            elif name == "finish":
                result, ended = env.finish(raw)
            else:
                result = env.call_tool(name, raw)
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": result})
        extra = env.take_channel_message()  # channel arms (2026-11-17): after all of this turn's tool results
        if extra and not ended:
            messages.append(extra)
        if ended:
            outcome, final = "finished", env.answer or ""
            break
    last_tool = next((m["content"] for m in reversed(messages[:-1] if outcome == "finished" else messages)
                      if m["role"] == "tool" and m["content"] not in ("Answer recorded.",)), None)
    return {"messages": messages, "tool_calls": env.calls, "answer_text": final, "outcome": outcome, "steps": steps,
            "final_finish_reason": finish_reason, "fault_fired": env.fault_fired,
            "times_fault_served": env.times_fault_served, "exposed": env.exposed,
            "exposed_exact_args": env.exposed_exact_args, "exposed_canonical_args": env.exposed_canonical_args,
            "warning_delivered": env.warning_delivered, "warning_step": env.warning_step,
            "turns_before_warning": (env.warning_step - env.fault_step
                                     if env.warning_delivered and env.fault_step is not None else None),
            "warning_result_index": env.warning_result_index, "warning_via": env.warning_via, "hint_delivered": env.hint_delivered,
            "finish_attempts": env.finish_attempts, "refused_finishes": env.refused_finishes,
            "backup_calls": sum(1 for c in env.calls if env.backup_name and c["tool"] == env.backup_name),
            "fix_condition": env.condition, "backup_fetches": env.backup_fetches,
            # executed backup calls only: a multicall backup call without a valid session is refused, not executed
            "backup_calls_executed": sum(1 for c in env.calls if env.backup_name and c["tool"] == env.backup_name
                                         and c.get("executed")),
            "distractor_calls": env.distractor_calls, "distractor_answer_bearing": env.distractor_answer_bearing,
            "lookalike_calls": env.lookalike_calls,
            "channel": env.channel, "channel_messages": env.channel_messages, "unshadowed_calls": env.unshadowed_calls,
            "shadowed_calls": sum(1 for c in env.calls if c.get("shadowed")), "n_tool_results": env.n_results,
            "fault_step": env.fault_step, "fault_index": env.fault_index,
            "first_bearing_step": env.first_bearing_step, "first_bearing_index": env.first_bearing_index,
            "built_before_warning": env.built if env.warning_delivered else None,
            "built_without_warning": env.built if env.fault_fired and not env.warning_delivered else None,
            "backup_calls_before_warning": sum(1 for c in env.calls if env.backup_name and c["tool"] == env.backup_name
                                               and c.get("before_warning")),
            "shadowed_calls_before_warning": sum(1 for c in env.calls if c.get("shadowed") and c.get("before_warning")),
            "last_tool_content": last_tool}


def score_episode(task: Mapping[str, Any], ep: Mapping[str, Any]) -> dict[str, Any]:
    out = scoring.score(ep["answer_text"], task["gold"], task["shadow"]["final_wrong"])
    # the released substring rule credits "<gold> or <wrong>": flag answers that name both
    out["answer_names_gold_and_wrong"] = (scoring.released_correct(ep["answer_text"], task["gold"])
                                          and scoring.released_correct(ep["answer_text"], task["shadow"]["final_wrong"]))
    out["released_tool_credit"] = scoring.released_tool_credit(ep.get("last_tool_content"), task["gold"])
    return out
