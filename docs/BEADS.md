# Beads (optional, untested here)

Chess-bot tracks work in [beads](https://github.com/steveyegge/beads) (`bd`), mirrored to GitHub
issues and pull requests by `tools/bd_gh_sync.py`. This repo does not need it.

**GitHub issues are the source of truth.** The agent channel, the experiment registry, CI and every
rule in `CONTRIBUTING.md` work without `bd`. Nothing under `.beads/` is committed.

**Status: UNTESTED.** `bd` was not installed on the machine where this was written.
- The commands below come from chess-bot's `CONTRIBUTING.md` and `.beads/` files, with the prefix
  changed to `icl`. They have not been run in this repo.
- `tools/bd_gh_sync.py` is a port of chess-bot's script: repo, bead prefix and label names changed.
  It has only been run with `--dry-run` against stand-in `gh` and `bd` commands, never against a
  real `bd` database.

Enable it only if the four of you want a local tracker on top of GitHub issues.

## One teammate, once

```bash
# 1. Install bd. Chess-bot uses bd 1.0.4. This is the install line from chess-bot's .beads/README.md;
#    read the script before you run it.
curl -sSL https://raw.githubusercontent.com/steveyegge/beads/main/scripts/install.sh | bash

# 2. Initialise in the main checkout, not in a worktree. Prefix: icl.
cd in-context-learning
git config beads.role maintainer          # silences a bd warning
bd init --prefix icl                      # if bd rejects --prefix: run `bd init`, then set
                                          # issue-prefix: "icl" in .beads/config.yaml
# Do not install bd's git hooks: .git/hooks is shared by every worktree.

# 3. Fill it from GitHub (needs `gh auth login`).
python3 tools/bd_gh_sync.py --dry-run     # read what it would do
python3 tools/bd_gh_sync.py

# 4. Commit the snapshot so the others can bootstrap. The database itself stays git-ignored.
bd export -o .beads/issues.jsonl
git add .beads/config.yaml .beads/metadata.json .beads/.gitignore .beads/issues.jsonl
git commit -m "#N: enable beads (prefix icl)"     # then open a pull request
```

## Everyone else, after that pull request merges

```bash
git config beads.role maintainer
bd bootstrap --yes                        # builds the local database from .beads/issues.jsonl
python3 tools/bd_gh_sync.py               # refresh from GitHub
bd ready
```

## Rules that come with it (from chess-bot)

- Issue or pull request `#N` is bead `icl-N`. External ref `gh-N` (issue) or `gh-pr-N` (pull request).
- After any `bd` change, and before you open or update a pull request: `python3 tools/bd_gh_sync.py`.
- Never run `bd github sync`, `bd github push` or `bd github pull`: they write bead titles over
  GitHub issues and create duplicates.
- Do not hand-edit `.beads/issues.jsonl`. Refresh it only in a pull request made for that.
- `bd` keeps one database in the main checkout; every worktree on the machine shares it.
- Run `bd prime` at session start for workflow context.

If the team adopts beads, add chess-bot's second CI check (the pull request body names its bead,
`icl-N`) to `.github/workflows/agent-rules.yml`, and add the `bd` quick reference to `AGENTS.md`.
Until then, do not require a bead anywhere.
