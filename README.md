# Fictional ToolHop and the ToolHop run records

This repository accompanies the paper "LLM Agents Recover from Silent Tool Failures" and is shared for review. It
holds:

- **Fictional ToolHop**: ToolHop examples rewritten into an invented world, so that no hop value can be recalled
  from memory.
- **The builder** that makes fictional ToolHop from the ToolHop download, and the code that injects the silent
  failures and runs the agents.
- **The injected tasks**: the 100 real and 100 fictional ToolHop tasks the paper runs.
- **The records of every ToolHop run reported in the paper**: one ledger per model and backup condition, with every
  message, tool call and score.

The records of the other settings (ALFWorld, the search agent and ToolMaze) will be released with the final version.

## Layout

| Path | Contents |
|---|---|
| `recgap/settings/toolhop/fiction.py` | builds fictional ToolHop from ToolHop's `ToolHop.json` |
| `recgap/settings/toolhop/` | task building, failure injection, tool sandbox, agent loop, scoring (`run.py prep / run / score`) |
| `recgap/settings/common.py` | shared conditions, messages, model clients, cost ceiling and ledger |
| `data/settings/toolhop/fiction-2026-11-12/` | `ToolHop-fiction.json` (348 built examples, in ToolHop's format) and its build report |
| `data/settings/toolhop/tasks-silent-2026-10-16/` | the 100 real tasks (`tasks.json`), their build report, and the October real-ToolHop runs |
| `data/settings/toolhop/tasks-fiction-2026-11-12/` | the 100 fictional tasks (`tasks.json`) and their build report |
| `data/settings/toolhop/core-<condition>-<model>-<date>/` | November runs on real ToolHop |
| `data/settings/toolhop/fiction-<condition>-<model>-<date>/` | November runs on fictional ToolHop |
| `data/settings/toolhop/notools-*` | the check with no tools (the model answers from memory) |
| `data/settings/toolhop/pro-2026-10-17/`, `or-flag-2026-10-17/` | further October real-ToolHop runs |

The condition in a folder name is the backup condition (`named`, `hidden`, `multicall`, `lookalike`, `none`) or a
message type (`pointer`, `review` for the check request, `nofix-user` for the flag sent as a user message,
`baseline` for same-day clean runs, `late` for late flags). Each run folder has:

- `ledger.jsonl.gz`: one row per run (episode), with the condition (`arm`, `fix_condition`), model, repeat, the full
  message list, tool calls, the final answer, `passed`, and the code and prompt hashes.
- `operations.jsonl.gz`: one row per attempt, including infrastructure failures, which are never scored as task
  failures.
- `score.json`, `score.txt` where present: the summary written by `run.py score`.

Decompress before use: `gunzip -r data/settings/toolhop`.

## Requirements

Python 3 (tested with 3.15). Building and scoring need only the standard library. Running agents also needs `openai`
(model calls) and `wandb` (run logging); see `requirements.txt`. Tool code from ToolHop runs only inside the sandbox
in `recgap/settings/toolhop/sandbox.py`. Each function is first checked by `screen.py`.

## Rebuilding fictional ToolHop

1. Download ToolHop from Hugging Face (`bytedance-research/ToolHop`, revision
   `b439d7279af359fda46e8117ae4f0245b75f5c6b`) and place `data/ToolHop.json` at
   `data/settings/toolhop/raw/data/ToolHop.json`. Its sha256 is
   `0a51f71a44b7025645e452123af3caf2e348301922af91778e268db0188a7fab`.
2. Build:

   ```bash
   python3 -m recgap.settings.toolhop.fiction build --out fiction/ToolHop-fiction.json --workers 8
   ```

   The build takes about a minute on 8 cores. It uses `/usr/share/dict/words` to keep invented words from matching
   real ones. The stored file has sha256 `f8d6aa21436f491bd6451cd920385629ba65bd9dd04256f87e9681a7d72712e4`. A
   rebuild on the authors' machine gave the same 348 examples plus one more (`toolhop-109`), whose reference-call
   search ran into the sandbox's CPU limit in the stored build. That example is not among the 100 tasks.

## Tasks

`tasks.json` in each task folder lists the 100 tasks: the faulted hop, the wrong value, the shadow chain (the later
tools that answer as if the wrong value were true), the backup tool and the offline checks. The real tasks were made
with `run.py prep` (seed 20261016). The fictional tasks are the fictional twins of the 100 real tasks that pass the
same checks (86 of them), followed by the next eligible fictional tasks in the same seed order.

**Known problems in the fictional tasks.** A check after the runs found 21 of the 100 fictional tasks broken.
They are kept as run, so that the records match the paper:

- Lookups the tools cannot answer from the question's own wording (11): `toolhop-175`, `208`, `218`, `372`, `395`,
  `458`, `728`, `797`, `825`, `843`, `859`.
- Gold answers that keep a leading zero, which the prompt tells the agent to drop (6): `toolhop-336`, `337`, `365`,
  `376`, `761`, `919`.
- A real name left in the question (4): `toolhop-907`, `936`, `939`, `940`.
- Tools that return conflicting values (2, to review): `toolhop-161`, `692`.

## Scoring

```bash
gunzip -r data/settings/toolhop
python3 -m recgap.settings.toolhop.run score --out data/settings/toolhop/fiction-named-haiku-5.5-2026-11-12
```

## Running agents

Running agents makes paid model calls. Models are called through OpenRouter (`OPENROUTER_API_KEY`) or DeepSeek's own
API (`DEEPSEEK_API_KEY`), and each run logs to Weights & Biases (`WANDB_API_KEY`). Pass a cost ceiling:

```bash
python3 -m recgap.settings.toolhop.run run --out <new folder> \
    --tasks-from data/settings/toolhop/tasks-fiction-2026-11-12 \
    --model haiku-5.5 --fix named --tasks 10 --ceiling-usd 0.50 --confirm-paid-run
```

## Licence and attribution

ToolHop (Junjie Ye et al., "ToolHop: A Query-Driven Benchmark for Evaluating Large Language Models in Multi-Hop Tool
Use", ACL 2025, https://aclanthology.org/2025.acl-long.150/; data at https://huggingface.co/datasets/bytedance-research/ToolHop) is released under CC BY 4.0 (data) and Apache 2.0 (code). Fictional ToolHop, the
injected tasks and the run records are derived from ToolHop's data and contain its tool code. See `NOTICE`. The
licence for this repository's own code will be added with the public release.
