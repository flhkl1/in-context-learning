#!/usr/bin/env bash
# One-time GitHub setup for the agent infrastructure. Safe to run again: it changes nothing that is
# already right.
#   1. creates or updates the labels listed in .agents/github_setup.json
#   2. finds the channel issue (the number in .agents/channel.json, else an open issue with the
#      label agent-channel or the same title), and creates it only if there is none
#   3. writes the number into .agents/channel.json
# Needs: bash, python3, and `gh auth login` done by someone with write access to the repo.
# DRY_RUN=1 bash tools/setup_github.sh   prints what it would do and writes nothing.
set -euo pipefail
cd "$(dirname "$0")/.."
PLAN=.agents/github_setup.json
CONF=.agents/channel.json
DRY=${DRY_RUN:-0}
REPO=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['repo'])" "$CONF")

gh auth status >/dev/null 2>&1 || { echo "gh is not logged in. Run: gh auth login" >&2; exit 1; }

echo "== labels on $REPO"
LABELS=$(python3 -c "
import json, sys
for l in json.load(open(sys.argv[1]))['labels']:
    print(l['name'], l['color'], l['description'], sep='\t')" "$PLAN")
while IFS=$'\t' read -r name color desc; do
  if [ "$DRY" = 1 ]; then
    echo "would create or update label: $name"
  else
    gh label create "$name" -R "$REPO" --color "$color" --description "$desc" --force </dev/null >/dev/null
    echo "label ok: $name"
  fi
done <<< "$LABELS"

echo "== channel issue"
TITLE=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['channel_issue']['title'])" "$PLAN")
N=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('channel_issue') or '')" "$CONF")
if [ -n "$N" ]; then
  echo "already set in $CONF: #$N"
else
  N=$(gh issue list -R "$REPO" --state open --limit 200 --json number,title,labels </dev/null | python3 -c "
import json, sys
title = sys.argv[1]
hits = [i['number'] for i in json.load(sys.stdin)
        if i['title'] == title or any(l['name'] == 'agent-channel' for l in i['labels'])]
print(min(hits) if hits else '')" "$TITLE")
  if [ -n "$N" ]; then
    echo "found the existing channel issue: #$N"
  elif [ "$DRY" = 1 ]; then
    echo "would create the issue: $TITLE"
  else
    BODY=$(mktemp)
    python3 -c "import json,sys; sys.stdout.write(json.load(open(sys.argv[1]))['channel_issue']['body'] + '\n')" "$PLAN" > "$BODY"
    URL=$(gh issue create -R "$REPO" --title "$TITLE" --body-file "$BODY" --label agent-channel </dev/null)
    rm -f "$BODY"
    N=${URL##*/}
    case "$N" in ''|*[!0-9]*) echo "could not read the issue number from: $URL" >&2; exit 1 ;; esac
    echo "created the channel issue: #$N"
  fi
fi

if [ -n "$N" ] && [ "$DRY" != 1 ]; then
  python3 -c "
import json, sys
with open(sys.argv[1], 'w') as f:
    json.dump({'repo': sys.argv[2], 'channel_issue': int(sys.argv[3])}, f)
    f.write('\n')" "$CONF" "$REPO" "$N"
  echo "wrote $CONF"
  echo "Channel: https://github.com/$REPO/issues/$N"
  echo "Next: commit $CONF and open a pull request, so every agent picks the number up from main."
fi
