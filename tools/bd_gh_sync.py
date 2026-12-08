#!/usr/bin/env python3
"""UNTESTED. Two-way sync between GitHub issues/PRs and beads (bd) for this repo.

UNTESTED: a port of chess-bot's tools/bd_gh_sync.py with the repo, the bead prefix (icl) and the
label names changed. `bd` was not installed where the port was written, so it has never run against
a real bd database. Run `--dry-run` first and read every line it prints. Beads is optional in this
repo (docs/BEADS.md); GitHub issues are the source of truth and nothing else depends on this file.

GitHub is the source of truth for existence/text/labels. Beads is the local
working surface for status and priority. Rules:

  * bead id is `icl-<N>` for issue #N or PR #N (GitHub shares one number space).
  * external ref: `gh-N` for issues, `gh-pr-N` for PRs; PR beads get label `pr`.
  * every GitHub label is kept as a bd label, plus `milestone: <title>` if set.
  * pull: GitHub -> bead (create / update changed fields only).
  * push: a bead whose status/priority changed locally since the last sync
    (recorded in bead metadata `gh_synced`) is pushed to GitHub as the
    `status:` / priority labels (and issue open/closed state). PRs only get
    labels; a PR is never closed or reopened from here.
  * dependencies: `docs/beads_deps.txt` ("icl-A icl-B" = A is blocked by B) and
    PR -> issue links (`Closes #N`, `Refs #N`, ...) in PR bodies.

Never use bare `bd github sync`: it pushes bead titles over GitHub issues and
creates duplicates. Use this script. Auth comes from the `gh` CLI; no token is
stored anywhere. Safe to run repeatedly. `--dry-run` writes nothing.
"""
import argparse, json, os, re, subprocess, sys

REPO = os.environ.get("BD_GH_REPO", "flhkl1/in-context-learning")
PREFIX = os.environ.get("BD_PREFIX", "icl")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPS_FILE = os.path.join(ROOT, "docs", "beads_deps.txt")
DRY = False

STATUS_FROM_LABEL = {
    "status: todo": "open", "status: in progress": "in_progress",
    "status: blocked": "blocked", "status: needs user input": "blocked",
    "status: done": "closed",
}
LABEL_FROM_STATUS = {"open": "status: todo", "in_progress": "status: in progress",
                     "blocked": "status: blocked", "deferred": "status: blocked",
                     "closed": "status: done"}
TYPE_FROM_LABEL = [("type: bug", "bug"), ("type: feature", "feature"), ("type: experiment", "task"),
                   ("type: paper", "task"), ("type: docs", "chore"), ("type: infra", "chore")]
PRIO = re.compile(r"^P([0-3]): ")
LINK = re.compile(r"(?i)\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?|refs?|part of|for|issue|bead)\s*:?\s*#(\d+)")


def run(cmd, check=True):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if check and r.returncode:
        sys.exit(f"FAILED {' '.join(cmd)}\n{r.stderr or r.stdout}")
    return r.stdout


def act(cmd):
    print("  $", " ".join(cmd[:6]) + (" ..." if len(cmd) > 6 else ""))
    if not DRY:
        run(cmd)


def gh_json(kind, state):
    fields = "number,title,body,state,labels,assignees,milestone,url"
    if kind == "pr":
        fields += ",headRefName,isDraft,mergedAt"
    out = run(["gh", kind, "list", "-R", REPO, "--state", state, "--limit", "500", "--json", fields])
    return json.loads(out)


def derive(item, is_pr):
    """Desired bead fields from a GitHub issue/PR."""
    labels = [l["name"] for l in item["labels"]]
    status = "open"
    for l in labels:
        if l in STATUS_FROM_LABEL:
            status = STATUS_FROM_LABEL[l]
    if item["state"] in ("CLOSED", "MERGED"):
        status = "closed"
    prio = 2
    for l in labels:
        m = PRIO.match(l)
        if m:
            prio = int(m.group(1))
    typ = "chore" if is_pr else "task"
    if not is_pr:
        for lab, t in TYPE_FROM_LABEL:
            if lab in labels:
                typ = t
                break
    bl = list(labels)
    if item.get("milestone"):
        bl.append("milestone: " + item["milestone"]["title"])
    if is_pr:
        bl.append("pr")
    assignee = item["assignees"][0]["login"] if item["assignees"] else ""
    n = item["number"]
    desc = (item["body"] or "").strip()
    if is_pr:
        desc = f"PR from branch `{item['headRefName']}`.\n\n{desc}"
    return dict(id=f"{PREFIX}-{n}", ref=f"gh-pr-{n}" if is_pr else f"gh-{n}", title=item["title"],
                desc=desc, status=status, prio=prio, type=typ, labels=sorted(bl),
                assignee=assignee, url=item["url"])


def beads():
    out = run(["bd", "list", "--all", "--json", "--limit", "0"])
    return {b["id"]: b for b in json.loads(out)} if out.strip() else {}


def synced(b):
    try:
        return json.loads((b.get("metadata") or {}).get("gh_synced", "{}"))
    except ValueError:
        return {}


def mark(bid, status, prio):
    act(["bd", "update", bid, "--set-metadata", "gh_synced=" + json.dumps({"s": status, "p": prio})])


def set_labels(n, add, remove):
    """Label edits via REST (`gh pr edit` breaks on the Projects-classic sunset)."""
    for l in remove:
        act(["gh", "api", "-X", "DELETE", "--silent",
             f"repos/{REPO}/issues/{n}/labels/" + l.replace(" ", "%20").replace(":", "%3A")])
    if add:
        cmd = ["gh", "api", "-X", "POST", "--silent", f"repos/{REPO}/issues/{n}/labels"]
        for l in add:
            cmd += ["-f", "labels[]=" + l]
        act(cmd)


def push(b, d, is_pr, item):
    """Push local status/priority change to GitHub. Returns True if pushed."""
    rec = synced(b)
    n = d["id"][len(PREFIX) + 1:]
    have = [x["name"] for x in item["labels"]]
    ls, lp = b["status"], b["priority"]
    changed = False
    if rec.get("s") and ls != rec["s"] and d["status"] == rec["s"]:
        want = LABEL_FROM_STATUS.get(ls, "status: todo")
        set_labels(n, [want] if want not in have else [], sorted({l for l in LABEL_FROM_STATUS.values() if l != want and l in have}))
        if not is_pr and ls == "closed" and item["state"] == "OPEN":
            act(["gh", "issue", "close", n, "-R", REPO])
        if not is_pr and ls != "closed" and item["state"] == "CLOSED":
            act(["gh", "issue", "reopen", n, "-R", REPO])
        changed = True
    if rec.get("p") is not None and lp != rec["p"] and d["prio"] == rec["p"]:
        names = {0: "P0: critical", 1: "P1: high", 2: "P2: medium", 3: "P3: low"}
        if lp in names:
            set_labels(n, [names[lp]], [v for k, v in names.items() if k != lp and v in have])
            changed = True
    if changed:
        act(["bd", "update", d["id"], "--set-metadata", "gh_synced=" + json.dumps({"s": ls, "p": lp})])
    return changed


def pull_one(b, d):
    if b is None:
        cmd = ["bd", "create", d["title"], "--id", d["id"], "-t", d["type"], "-p", str(d["prio"]),
               "--external-ref", d["ref"], "-d", d["desc"] or "(no description)", "--silent",
               "-l", ",".join(d["labels"])]
        if d["assignee"]:
            cmd += ["-a", d["assignee"]]
        print("create", d["id"], d["title"][:60])
        act(cmd)
        if d["status"] == "closed":
            act(["bd", "close", d["id"], "-r", "closed on GitHub"])
        elif d["status"] != "open":
            act(["bd", "update", d["id"], "--status", d["status"]])
        mark(d["id"], d["status"], d["prio"])
        return
    cmd, why = ["bd", "update", d["id"]], []
    for key, flag in (("title", "--title"), ("assignee", "--assignee")):
        if (b.get(key) or "") != d[key]:
            cmd += [flag, d[key]]; why.append(key)
    if (b.get("description") or "").strip() != (d["desc"] or "(no description)"):
        cmd += ["--description", d["desc"] or "(no description)"]; why.append("body")
    if sorted(b.get("labels") or []) != d["labels"]:
        cmd += ["--set-labels", ",".join(d["labels"])]; why.append("labels")
    if b.get("external_ref") != d["ref"]:
        cmd += ["--external-ref", d["ref"]]; why.append("ref")
    if b["priority"] != d["prio"]:
        cmd += ["-p", str(d["prio"])]; why.append("priority")
    if b["status"] != d["status"] and d["status"] != "closed" and b["status"] != "closed":
        cmd += ["--status", d["status"]]; why.append("status")
    if why and len(cmd) > 3:
        print("update", d["id"], why)
        act(cmd)
    if b["status"] != d["status"] and d["status"] == "closed":
        print("close", d["id"]); act(["bd", "close", d["id"], "-r", "closed on GitHub"])
    elif b["status"] == "closed" and d["status"] != "closed":
        print("reopen", d["id"]); act(["bd", "reopen", d["id"]])
        if d["status"] != "open":
            act(["bd", "update", d["id"], "--status", d["status"]])
    if synced(b) != {"s": d["status"], "p": d["prio"]} or why:
        mark(d["id"], d["status"], d["prio"])


def deps(items):
    pairs = set()
    if os.path.exists(DEPS_FILE):
        for line in open(DEPS_FILE):
            line = line.split("#")[0].strip()
            if line:
                a, b = line.split()[:2]
                pairs.add((a, b))
    known = {f"{PREFIX}-{i['number']}" for i, _ in items}
    for it, is_pr in items:
        if is_pr:
            for m in LINK.finditer(it["body"] or ""):
                t = f"{PREFIX}-{m.group(1)}"
                if t in known and t != f"{PREFIX}-{it['number']}":
                    pairs.add((f"{PREFIX}-{it['number']}", t, "related"))
    return pairs


def apply_deps(pairs):
    for p in sorted(pairs):
        a, b = p[0], p[1]
        typ = p[2] if len(p) > 2 else "blocks"
        out = run(["bd", "show", a, "--json"], check=False)
        have = out and f'"{b}"' in out
        if not have:
            print("dep", a, "->", b, typ)
            act(["bd", "dep", "add", a, b, "--type", typ] if typ != "blocks" else ["bd", "dep", "add", a, b])


def main():
    global DRY
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="sync", choices=["sync", "pull", "push"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    DRY = a.dry_run
    items = [(i, False) for s in ("open", "closed") for i in gh_json("issue", s)]
    items += [(i, True) for s in ("open", "closed", "merged") for i in gh_json("pr", s)]
    cur = beads()
    for it, is_pr in items:
        d = derive(it, is_pr)
        b = cur.get(d["id"])
        if b is not None and a.cmd in ("sync", "push") and push(b, d, is_pr, it):
            continue  # re-run pull next time so both sides settle after the push
        if a.cmd in ("sync", "pull"):
            pull_one(b, d)
    if a.cmd in ("sync", "pull"):
        apply_deps(deps(items))
    print("done" + (" (dry run, nothing written)" if DRY else ""))


if __name__ == "__main__":
    main()
