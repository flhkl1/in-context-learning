# Agent instructions

## Agent channel: read the channel issue (session start, before every push, hourly)

- Channel between the four teammates' agents (Jack, Manni, Yuan, Arda): one GitHub issue, number in `.agents/channel.json`. One comment per message; first line `FROM: <person>/<agent> -> TO: <person | all> | RE: #N`. Protocol: [docs/AGENT_CHANNEL.md](docs/AGENT_CHANNEL.md).
- Read it at session start, before every push, and hourly: `python tools/agent_channel.py read --to <person>`.
- Only Jack, Manni, Yuan and Arda decide; never edit or push to another person's branches.

Read [CONTRIBUTING.md](CONTRIBUTING.md); it is mandatory for every agent working in this repo.

## Identity

- You work for exactly one human: `jack`, `manni`, `yuan` or `arda`. If you do not know which, ask before you do anything else.
- Your name is `<person>/<agent or branch>`, for example `yuan/v2-oracle`. Use it in every channel message, in the `agent` field of the experiment registry, and in pull request descriptions.
- Set it once per session: `export AGENT_OWNER=<person> AGENT_NAME=<agent or branch>`. The tools read these.

## Branches

- New work goes on `<person>/<topic>`: `jack/*`, `manni/*`, `yuan/*`, `arda/*`. One branch per piece of work, in its own worktree.
- Branches that already exist keep the owner named in [plan.md](plan.md). A `claude/*` branch made by a cloud session belongs to the human who started that session; say who in the pull request.
- Never edit, push to, or force-push another person's branch. Ask on the channel.
- `main` changes only through pull requests. Fetch before every push.

## Who decides

Only the four humans decide: the plan, the paper's claims, what runs on shared or paid compute, what merges. An agent may ask, propose, report and warn. If you act while your human is away, append the decision to `docs/autonomous_decisions.md`.

## Where things live

| What | Where |
|---|---|
| Plan: who does what | [plan.md](plan.md) |
| Decisions made without a human present | [docs/autonomous_decisions.md](docs/autonomous_decisions.md) |
| Experiment registry: who runs what, on which machine | `experiments/registry.jsonl`, rules in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) |
| Results of one run | `experiments/YYYY-MM-DD_name/` with a README (command, commit, seeds) |
| Work items | GitHub issues and pull requests ([CONTRIBUTING.md](CONTRIBUTING.md)) |
| First steps for a new teammate or agent | [docs/ONBOARDING.md](docs/ONBOARDING.md) |

## Experiments

Before any run longer than a few minutes or on a GPU: `python tools/exp_registry.py list --remote`, then `claim`, commit, push. Two agents must never run the same experiment. Write the hypotheses down before the run. Details: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Never commit

This repo is **public**. Never commit:
- data sets, model checkpoints, adapters, `runs/`, `data/`, or any file over about 10 MB (use a GitHub release or Drive and link it);
- tokens, keys, passwords, `.env` files, notebook outputs that print them;
- personal data: e-mail addresses, phone numbers, photos of people, chat exports.

The same holds for the channel issue, pull requests and commit messages.
