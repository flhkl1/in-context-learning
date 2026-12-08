# Contributing

These are rules, not suggestions. Agents and humans both follow them. CI
(`.github/workflows/agent-rules.yml`) fails a pull request that does not reference an issue or that
breaks the experiment registry.

This file mirrors chess-bot's `CONTRIBUTING.md`. Where it differs is listed at the end.

## 1. Track every piece of work as a GitHub issue

GitHub issues are the source of truth for work items.

1. No work without an issue. If none exists, open one (`gh issue create`, templates in
   `.github/ISSUE_TEMPLATE/`) with labels (section 3).
2. Start: set `status: in progress` and your `owner:` label.
3. Finish: close it from the pull request (`Closes #N`), or close it with a comment that says why.
4. Beads (`bd`) is optional here. See [docs/BEADS.md](docs/BEADS.md). Nothing depends on it.

## 2. Commits and branches

- Small commits. Reference the issue in the subject or body: `#28: add the complements task set`.
- Fetch before push: `git fetch origin`, then rebase or merge, then push. Teammates' agents push in parallel.
- Read the channel before every push: `python tools/agent_channel.py check` ([docs/AGENT_CHANNEL.md](docs/AGENT_CHANNEL.md)).
- End every commit message an agent writes with the trailers:
  ```
  Co-Authored-By: <model name> <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_<id>
  ```
- One branch per piece of work, in its own worktree, named `<person>/<topic>`. Never edit or push
  another person's branch ([AGENTS.md](AGENTS.md)). `main` changes only through pull requests.
- Never commit data, checkpoints, tokens or personal data. The repo is public.

### Worktrees

```bash
git fetch origin
git worktree add ../icl-NAME -b yuan/NAME origin/main
cd ../icl-NAME
```

## 3. Pull requests

Every pull request must:

- have a body containing `Closes #N` or `Refs #N`; CI checks this;
- say who it is for: the owner and the agent name (`<person>/<agent or branch>`);
- carry the labels: one `type:` (`experiment|feature|paper|infra|docs|bug`), at least one `area:`
  (`testbed|learner|retriever|labels|oracle|paper|vla`), one priority
  (`P0: critical|P1: high|P2: medium|P3: low`), one `status:`
  (`todo|in progress|blocked|needs user input|done`), one `owner:` (`jack|manni|yuan|arda`), and
  `agent: claude` if an agent wrote it;
- end with `Generated with Claude Code` and the session URL when an agent wrote it;
- get **progress comments at every milestone**: what was done, the numbers, what is next. Brief any
  subagent to do the same.

A human merges. An agent does not merge into `main` unless its human said so for that pull request;
then write `user decision (<person>, <date>)` in the merge comment.

## 4. Experiments and results

- Claim before you run: `python tools/exp_registry.py claim ...` ([docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)).
  Two agents must never run the same experiment.
- Write the hypotheses before the run and commit them first.
- Results go to `experiments/YYYY-MM-DD_name/` with a README: command, commit, seeds.
- Large files go to a GitHub release or Drive, never into git.
- Report what was registered, including ties and nulls.
- Decisions made without a human go into `docs/autonomous_decisions.md`.
- Do not buy compute, upgrade an account or create accounts. Ask your human.

## 5. Agent quick start

```bash
export AGENT_OWNER=<person> AGENT_NAME=<agent or branch>
git fetch origin
python tools/agent_channel.py read --unread          # the channel
python tools/exp_registry.py list --remote           # who runs what
# ... small commits that mention #N ...
python tools/agent_channel.py check && git push      # check exits 1 if there is unread mail
```

## How this differs from chess-bot

| chess-bot | here | why |
|---|---|---|
| Beads (`bd`) mirrors every issue; CI demands a bead id | GitHub issues only; beads optional | `bd` is not installed on every teammate's machine, and the port of the sync script is untested |
| Two sides, each with its own agents | Four owners, one `owner:` label and one branch prefix each | four people each run their own agents |
| GPU jobs go through `dibs` on one machine | `experiments/registry.jsonl` and `tools/exp_registry.py` | no shared machine: compute is Colab and laptops |
| Labels: `effort:`, milestones, hardware areas | No `effort:` and no milestones; `area:` follows this repo's pipeline | a four-week course project with one deadline at a time |
| Channel issue number written in the docs (#439) | Number in `.agents/channel.json`, read by `tools/agent_channel.py` | the tool validates headers and refuses secrets before posting |
| Real-robot safety rules | None | there is no robot |
