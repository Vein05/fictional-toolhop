# Fictional ToolHop

An agent asks a tool who starred in *Lady in a Cage*. The tool silently returns the wrong name. The agent can still
get the task right if it already knows the answer is Olivia de Havilland. So a test on real facts mixes two abilities:
recovering from a bad tool, and remembering the right answer.

Fictional ToolHop separates them. Every ToolHop example is rewritten into an invented world with invented names and
shifted years, and the tools answer in that world. The agent asks for the star of *Rerk in a Kround*, gets a wrong
name, and has nothing in memory to check it against.

![Success after a silent tool failure, with and without a flag, on real ToolHop, fictional ToolHop, ALFWorld and search](assets/overview.png)

Each box is one setting. On the left the agent is not told about the failure. On the right a flag says "this result
is wrong" and names no fix. Bars give task success in all runs with the failure. The dashed mark is success in clean
runs. Without a flag, agents recover on real ToolHop (45%) but almost never on the fictional copy (6%). With a flag
they recover in both.

This repository accompanies the paper "LLM Agents Recover from Silent Tool Failures When Told or When They Know Better" and is shared for review. It
contains fictional ToolHop, the code that builds it, the 100 real and 100 fictional tasks the paper runs, the 74 tasks
run with the same wrong value in both worlds, and the record of every ToolHop run the paper reports. The records of the other settings (ALFWorld, the search agent and
ToolMaze) will be released with the final version.

## Running it

Python 3 (tested with 3.15). Scoring and rebuilding use only the standard library.

**1. Score the stored runs** (free, no download needed).

```bash
gunzip -r data/settings/toolhop
python3 -m recgap.settings.toolhop.run score --out data/settings/toolhop/fiction-named-haiku-5.5-2026-11-12
```

This writes `score.json` and `score.txt` into the folder. Any run folder under `data/settings/toolhop/` works the
same way.

**2. Rebuild fictional ToolHop** (free, about a minute on 8 cores).

Download ToolHop from Hugging Face (`bytedance-research/ToolHop`, revision
`b439d7279af359fda46e8117ae4f0245b75f5c6b`) and put its `data/ToolHop.json` at
`data/settings/toolhop/raw/data/ToolHop.json`. That file's sha256 is
`0a51f71a44b7025645e452123af3caf2e348301922af91778e268db0188a7fab`. Then:

```bash
python3 -m recgap.settings.toolhop.fiction build --out fiction/ToolHop-fiction.json --workers 8
```

The builder reads `/usr/share/dict/words` so that no invented word is a real one. The stored file
(`data/settings/toolhop/fiction-2026-11-12/ToolHop-fiction.json`, 348 examples) has sha256
`f8d6aa21436f491bd6451cd920385629ba65bd9dd04256f87e9681a7d72712e4`. A rebuild on our machine gave the same 348
examples and one more, `toolhop-109`. In the stored build, that example's reference-call search hit the sandbox's CPU
limit and was dropped. It is not among the 100 tasks.

**3. Run an agent** (paid model calls).

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=...   # or DEEPSEEK_API_KEY for DeepSeek's own API
export WANDB_API_KEY=...        # every run logs to Weights & Biases
python3 -m recgap.settings.toolhop.run run --out runs/my-first-run \
    --tasks-from data/settings/toolhop/tasks-fiction-2026-11-12 \
    --model haiku-5.5 --fix named --tasks 10 --ceiling-usd 0.50 --confirm-paid-run
```

The run stops at the `--ceiling-usd` cost ceiling. `--fix` picks the backup condition: `named` (the flag names
a backup tool), `hidden`, `multicall`, `lookalike` or `none`. Tool code from ToolHop is never imported. It runs in a
separate restricted Python process (`recgap/settings/toolhop/sandbox.py`) after a static check (`screen.py`).

## One task in both worlds

Task `toolhop-12` asks: *What is the result of subtracting 8 from the reverse of the birth year of the star of "Lady
in a Cage"?* It takes four tool calls, and each one uses the answer of the one before.

| Hop | Tool | Real | Fictional | Wrong value served |
|---|---|---|---|---|
| 1 | `movie_star_finder` | Olivia de Havilland | Prinhem de Sindstavrut | Magda Szubanski / Cezoummom Prin |
| 2 | `biographical_info_retriever` | 1916 | 1887 | 1911 / 1882 |
| 3 | `reverse_number_advanced` | 6191 | 7881 | 1191 / 2881 |
| 4 | `advanced_arithmetic_calculator` | 6183 | 7873 | 1183 / 2873 |

In the failure runs the first tool returns the wrong name. Every later tool then answers as if that name were right,
so nothing downstream looks broken and the run ends with 1183 (real) or 2873 (fictional). The tool names, their
arguments and the arithmetic are the same in both worlds. Only the facts change.

## What is in the repository

| Path | Contents |
|---|---|
| `recgap/settings/toolhop/fiction.py` | the fictional ToolHop builder |
| `recgap/settings/toolhop/` | task building and checks (`chain.py`, `tasks.py`), the failure and the agent loop (`core.py`), the tool sandbox, scoring, and the command line (`run.py prep / run / score`) |
| `recgap/settings/common.py` | conditions, messages, model clients, cost ceiling and the ledger, shared with the paper's other settings |
| `data/settings/toolhop/fiction-2026-11-12/` | fictional ToolHop in ToolHop's own format, and its build report |
| `data/settings/toolhop/tasks-silent-2026-10-16/` | the 100 real tasks (`tasks.json`), their build report, and the October runs on them |
| `data/settings/toolhop/tasks-fiction-2026-11-12/` | the 100 fictional tasks (`tasks.json`) and their build report |
| `recgap/settings/toolhop/matched.py` | builds the matched tasks: each fictional twin gets the real task's own wrong values, mapped into the fictional world |
| `data/settings/toolhop/tasks-matched-2026-12-20/` | the 74 matched tasks in both worlds (`real/tasks.json`, `fictional/tasks.json`, same ids and order) and the build report, which lists the 12 of 86 paired tasks dropped and why |
| `data/settings/toolhop/matched-<world>-<model>-2026-12-20/` | December runs on the matched tasks, with the same wrong value in both worlds |
| `data/settings/toolhop/core-<condition>-<model>-<date>/` | November runs on real ToolHop |
| `data/settings/toolhop/fiction-<condition>-<model>-<date>/` | November runs on fictional ToolHop |
| `data/settings/toolhop/notools-*/` | models asked each question with no tools, to see what they answer from memory |
| `data/settings/toolhop/pro-2026-10-17/`, `or-flag-2026-10-17/` | more October runs on real ToolHop |

The condition in a folder name is a backup condition (`named`, `hidden`, `multicall`, `lookalike`, `none`) or a
message type: `pointer` (points to the backup tool without saying anything is wrong), `review` (asks the agent to check), `nofix-user`
(the flag sent as a user message), `late` (the flag arrives some turns later) and `baseline` (clean runs made the same
day).

The December `matched-*-deepseek-flash-1017-or-*` runs were answered by DeepSeek V4.1 Flash 1214, not 1017: the
provider had switched models without an error. The folder names and the ledgers' `model` field say 1017; each reply's
`response_model` gives the model that answered. The four `core-*-deepseek-v4-pro-0813-or-2026-11-11` folders are an
unfinished set of runs that the paper does not report.

Each `tasks.json` entry holds the question, the gold answer, every hop with its tool schema and reference call, the
hop that fails, the wrong value for each hop, and the results of the offline checks. The real tasks come from
`run.py prep` with seed 20261016. The fictional tasks are the fictional twins of the real tasks that pass the same
checks (86 of them), followed by the next eligible fictional tasks in the same seed order. `paired_with_real` is true for
those 86.

## The run records

Each run folder holds two files:

- `ledger.jsonl.gz` has one row per run. A row holds the condition (`arm`, `fix_condition`), the model and repeat,
  the full message list, every tool call and result, the final answer, `passed`, and the hashes of the code and the
  prompt it ran with.
- `operations.jsonl.gz` has one row per attempt. Attempts that failed for infrastructure reasons, such as provider
  errors, are kept here and are never scored as task failures.

## Known problems

A check after the runs found 21 of the 100 fictional tasks broken. They are kept exactly as run, so
the records match the paper.

- 11 ask for a lookup the tool cannot answer from the question's wording. The question says "Mapra. Telthouth'S"
  and the tool only answers to "Mapra Telthouth's". Tasks `toolhop-175`, `208`, `218`, `372`, `395`, `458`, `728`,
  `797`, `825`, `843`, `859`.
- 6 have a gold answer with a leading zero, which the prompt tells the agent to drop: `toolhop-336`, `337`, `365`,
  `376`, `761`, `919`.
- 4 still contain a real name: `toolhop-907`, `936`, `939`, `940`.
- 2 more have tools that return conflicting values and are under review: `toolhop-161`, `692`.

Some breakage comes from ToolHop's own tools and affects both worlds. `syllable_counter` counts vowels, and
`film_info_retriever` fails whenever `exact_match` is false.

## Licence and attribution

Fictional ToolHop, the tasks and the run records are derived from ToolHop (Junjie Ye et al., "ToolHop: A
Query-Driven Benchmark for Evaluating Large Language Models in Multi-Hop Tool Use", ACL 2025,
https://aclanthology.org/2025.acl-long.150/; data at https://huggingface.co/datasets/bytedance-research/ToolHop).
ToolHop's data is CC BY 4.0 and its code, including the tool functions inside each example, is Apache 2.0. `NOTICE`
lists what we changed. Our own code, in `recgap/`, is under
the MIT License (`LICENSE`). It does not cover the ToolHop material in `data/`, which keeps the licences above.
