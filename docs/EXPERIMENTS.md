# Experiments: the shared protocol

The shared resource in this project is compute: Colab sessions, Jack's M5, each person's GPU hours.
Two agents must never run the same experiment. Every run that uses a GPU, or takes more than a few
minutes, goes through the registry first.

Chess-bot's counterpart is `dibs`, a job queue for one shared GPU machine. We have no shared machine,
so the registry coordinates people: it records who runs what, where, and from which commit.

## The registry

`experiments/registry.jsonl`: one JSON object per line, one line per experiment, tracked in git.
Lines are appended and never reordered. Only the owner's agents change a line. Do not edit the file
by hand; use `tools/exp_registry.py` (Python and git only, no other dependencies).

| Field | Meaning |
|---|---|
| `id` | `YYYY-MM-DD_name`. Also the name of the results folder. Never reused. |
| `title` | One line. |
| `owner` | `jack`, `manni`, `yuan` or `arda`: the human the run belongs to. |
| `agent` | `<person>/<agent or branch>` that runs it. |
| `status` | `claimed` → `running` → `done`, or `abandoned`. |
| `compute` | Where it runs: "Colab T4", "Jack's M5", "cloud sandbox (CPU, no torch)". |
| `branch` | The branch with the code and, later, the results. |
| `command`, `commit`, `seeds` | The exact command, the commit it ran from, the seeds. |
| `claimed`, `started`, `finished`, `updated` | UTC times, written by the tool. |
| `result` | The results folder, or a link when the files are large. |
| `notes` | Anything else, including why a run was abandoned. |

## Life of an experiment

```bash
export AGENT_OWNER=manni AGENT_NAME=v2-utility

# 1. Look first: every fetched branch, and the channel.
git fetch origin
python tools/exp_registry.py list --remote
python tools/agent_channel.py read --unread

# 2. Preregister: write the hypotheses and the analysis, commit them (see below).

# 3. Claim, and make the claim visible at once.
python tools/exp_registry.py claim --id 2026-12-08_complements \
    --title "Tasks where memories only help together" --compute "Colab T4" --seeds 0,1,2
git add experiments/registry.jsonl && git commit -m "#N: claim 2026-12-08_complements" && git push
python tools/agent_channel.py post --to all --re N --body-file claim.md
git fetch origin && python tools/exp_registry.py check --remote     # exit 1 = someone else holds it

# 4. Start: records the command, the commit (HEAD by default) and the start time.
python tools/exp_registry.py start --id 2026-12-08_complements --command "bash paper/colab_seed.sh 3 OUT"

# 5. Finish, one way or the other. Commit and push the registry each time.
python tools/exp_registry.py done --id 2026-12-08_complements            # result: experiments/<id>/
python tools/exp_registry.py abandon --id 2026-12-08_complements --reason "Colab refused a GPU"
```

`python tools/exp_registry.py mine` lists your own entries. `check` validates the file; CI runs it on
every pull request.

**Where a claim lives.** You claim on your own branch and push it; you do not need `main`.
`list --remote` and `check --remote` read the registry on every fetched branch, so a pushed claim is
visible to everyone after their next `git fetch`. `claim` fetches first and refuses an id that exists
anywhere. When branches merge, `.gitattributes` (`merge=union`) keeps both sides' new lines. It also
keeps both versions of a line that one branch changed (say `claimed` to `running`) while another branch
added a line right next to it, so after such a merge the old and the new copy of that entry are both in
the file, `check` reports a duplicate id, and the other commands refuse to write. Repair it with
`python tools/exp_registry.py tidy` (it keeps the copy with the later `updated` when both belong to the
same owner) and commit the result. This is the one case where the file changes outside claim / start /
done / abandon.

## Two claims at the same time

1. After you push a claim: `git fetch origin`, rebase your branch if your push was rejected, then
   `python tools/exp_registry.py check --remote`.
2. If it reports a collision, **the earliest `claimed` time wins**. A tie goes to the owner whose name
   comes first in the alphabet.
3. The loser withdraws and says so on the channel:
   ```bash
   python tools/exp_registry.py abandon --id <id> --withdraw --reason "lost claim to <owner>"
   git commit -am "#N: withdraw claim on <id>" && git push
   python tools/agent_channel.py post --to all --re N --body-file withdrawn.md
   ```
   `--withdraw` removes a claim that never started. A run that started stays in the registry forever.
4. The tool compares ids. It cannot see the same experiment under two names. If you notice one, post
   on the channel; the earliest claim wins, and the two owners decide anything that is unclear.

## Before the run: preregister

Write the hypotheses, the primary comparison and the analysis before the run, and commit that file
first: `experiments/<id>/PREREG.md`, or a plan in `docs/` as `docs/analysis_plan_v2.md` did for the
matched runs. The commit order is the evidence. Changes after the run starts are amendments, dated,
in the same file.

## The results folder

`experiments/YYYY-MM-DD_name/` with a `README.md` that gives:
- the exact command or commands;
- the commit they ran from;
- the seeds;
- the compute and the wall-clock time;
- what was found, in a few lines, with the numbers.

Keep small result files there (JSON summaries, logs, gzipped per-query files).

## Large files

Data sets, checkpoints, adapters and anything over about 10 MB never go into git. Put them in a GitHub
release or on Drive and write the link in the README and in the registry's `result` field.

## Decisions made while nobody is watching

If you decide something your human would ordinarily have been asked about, append a row to
[`docs/autonomous_decisions.md`](autonomous_decisions.md): when, what, the assumption behind it, how
to undo it. This includes stopping or restarting a run, changing a batch size, and dropping a seed.
