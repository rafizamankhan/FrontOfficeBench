# FrontOfficeBench

Can an AI agent complete the tasks of a new front-office hire? Each task is a call to a business's simulated front desk. 
The agent follows a written policy and uses tools to look up, book, move and cancel appointments, and is graded on what it leaves in the records.

v0.1 ships a generic **mock** domain (8 tasks: 5 public, 3 held out). Industry packs (trades, then hotel) plug in the same way.

## Quick start

```bash
pip install -e ".[dev]"            # add ,llm for real models
frontoffice check                  # self-test: oracle must score 1.0, broken/cheat agents must not
pytest -q

# Real model as the agent, real model as the caller, 4 tries per task
pip install -e ".[llm]"
cp .env.example .env             # paste ANTHROPIC_API_KEY, OPENAI_API_KEY, XAI_API_KEY, or GEMINI_API_KEY
frontoffice run --agent llm --model anthropic/claude-sonnet-5-5 \
                --caller-model anthropic/claude-haiku-5-5 --trials 4

# A shift: calls run in order on one database, mistakes carry forward
frontoffice run --agent llm --model ... --caller-model ... --state kept

frontoffice export --out dist/hf   # public split only, ready for a Hugging Face dataset repo
```

Results are saved in `runs/` with every transcript and the reason each failed call failed.

## Layout

```
src/frontoffice/
  environment/        engine, domain-agnostic
    db.py             state as a Pydantic model: load, copy, hash, flatten (for diffs)
    toolkit.py        @is_tool methods -> tool schemas; hidden assert_* checks; typed ToolError refusals
    environment.py    executes calls; replay() for grading
  data_model/
    task.py           task format: caller card, gold actions, allowed paths, assertions, communicate, meta
    message.py        messages and the trajectory
  domains/mock/       one industry pack = these three files + a data folder
    data_model.py     customers, providers, services, slots, appointments
    tools.py          10 agent tools + 3 hidden checks
    environment.py    loader: where the data lives, public/private task lists
  agent/              llm_agent.py (any LiteLLM model) and baselines (oracle, lazy_oracle, do_nothing, always_transfer)
  user/               simulated callers: LLM caller (plays the caller card) and a scripted caller for no-key runs
  orchestrator.py     the call loop
  evaluator.py        grading
  runner.py           trials, reset/kept state, pass^k
  registry.py         domain list
  export.py / cli.py
data/domains/mock/
  db.json  policy.md  tasks.json
  private/tasks.json  held-out split (gitignored, never exported)
```

## Inspired Choices

| Idea | From | Here |
|---|---|---|
| DB + toolkit + policy + simulated user, pass^k | tau2-bench | same shape, rewritten |
| Grade the final state, not the conversation | tau2-bench | `STATE` component |
| Grade by differences: missing / wrong / extra, with allowed paths | BackOfficeBench | `grade_state`; failures say what went wrong |
| State kept across calls | BackOfficeBench | `--state kept` |
| Typed refusals that change nothing | BackOfficeBench | `ToolError(code, message)` |
| Oracle and cheat agents as a quality gate | Terminal-Bench / Harbor | `frontoffice check` |
| Canary string, held-out split | Terminal-Bench, common practice | in every task and export |

## Grading

The reward is the product of the components a task lists in `reward_basis`:

- **STATE**: replay the gold calls on a copy of the starting state, then compare every changed field. Any missing, wrong or extra change fails.
- **ASSERTIONS**: hidden `assert_*` checks on the final state.
- **ACTIONS**: required calls that leave no trace in state (a transfer), and `forbidden_actions` that must not be called.
- **COMMUNICATE**: phrases the agent must say (e.g. the provider's name).

A call that hits the step limit or crashes scores 0. `nl_assertions` are copied onto the result for a future LLM judge and are not graded in v0. An `assertions` list is graded only when `ASSERTIONS` is in that task's `reward_basis`.

## Release plan

1. **Hugging Face** (public split): `frontoffice export`, then push `dist/hf` as a dataset repo. The card carries the canary.
2. **Held-out split** stays local. Official numbers are reported on public + private; public alone is for development.
3. **Harbor** (later): one Harbor task per call, with the agent in one container and the grader in a no-network sidecar, so the answer key never sits where the agent runs. That container setup is where a held-out key is safe; v0's in-process grader is fine for local work.

## Self-test results (v0.1)

These averages include the local held-out file (`data/domains/mock/private/tasks.json`, 3 tasks). That file is gitignored, so a fresh checkout runs the 5 public tasks only. The oracle still scores 1.0. The cheat averages change because two of the passes below are on held-out tasks.

| Agent | Avg reward | Meaning |
|---|---|---|
| oracle (reset and kept) | 1.00 | every task is solvable and the grader accepts the right answer |
| lazy_oracle (skips last call) | 0.25 | passes only the 2 tasks with no required change |
| do_nothing | 0.12 | 1 free point: refusal tasks pass for a passive agent |
| always_transfer | 0.12 | passes only the real transfer task |

## Next

- Run a real model and read the failures; rewrite any task where a failure is the task's fault.
- More tasks per capability (30+ public), then the trades pack.
- v1: a shift (a day of calls with `--state kept` and calls designed to interact), then a week with feedback.
