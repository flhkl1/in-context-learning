#!/usr/bin/env python3
"""Experiment registry: who runs what, on which machine, so no run is done twice.

One file, experiments/registry.jsonl, one JSON object per line. Lines are appended and never
reordered; only the owner's agents change an entry. Rules: docs/EXPERIMENTS.md.

  claim   --id YYYY-MM-DD_name --title T --compute C [--owner P] [--agent A] [--branch B]
          [--command CMD] [--seeds 0,1,2] [--notes N] [--no-fetch]
  start   --id ID [--command CMD] [--commit SHA] [--seeds 0,1,2] [--compute C]
  done    --id ID [--result PATH] [--notes N]
  abandon --id ID --reason WHY [--withdraw]
  list    [--status S] [--owner P] [--remote] [--json]
  mine    [--owner P] [--remote]
  check   [--remote]          exit 1 if the file is broken or two people hold the same id
  tidy                        after a merge: drop the older copy of an entry that is in the file twice

--remote also reads the registry on every fetched branch (refs/remotes/*), so a claim pushed on
someone's own branch is visible before it reaches main. Identity: --owner or $AGENT_OWNER, and
--agent or $AGENT_OWNER/$AGENT_NAME. No dependencies beyond Python 3.10+ and git.
Exit codes: 0 ok, 1 refused or check failed, 2 usage or file error.
"""
import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PEOPLE = ("jack", "manni", "yuan", "arda")
STATUSES = ("claimed", "running", "done", "abandoned")
FIELDS = ["id", "title", "owner", "agent", "status", "compute", "branch", "command", "commit", "seeds",
          "claimed", "started", "finished", "result", "notes", "updated"]
REQUIRED = ("id", "title", "owner", "status")
ID = re.compile(r"^\d{4}-\d{2}-\d{2}_[a-z0-9][a-z0-9_-]*$")


def die(msg, code=2):
    print("exp_registry: " + msg, file=sys.stderr)
    sys.exit(code)


def now():
    return os.environ.get("EXP_REGISTRY_NOW") or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def reg_path(a):
    return os.path.abspath(a.file or os.environ.get("EXP_REGISTRY_FILE")
                           or os.path.join(ROOT, "experiments", "registry.jsonl"))


def dump(e):
    ordered = {k: e.get(k) for k in FIELDS}
    ordered.update({k: v for k, v in e.items() if k not in FIELDS and not k.startswith("_")})
    return json.dumps(ordered, ensure_ascii=False)


def parse_text(text, src):
    """Text of a registry file -> (rows, problems). A row keeps its raw line so untouched lines never change."""
    rows, problems = [], []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except ValueError as err:
            problems.append(f"{src} line {n}: not JSON ({err})")
            continue
        if not isinstance(e, dict):
            problems.append(f"{src} line {n}: not a JSON object")
            continue
        rows.append({"line": n, "raw": line, "e": e})
    return rows, problems


def validate(rows, src):
    problems, seen = [], {}
    for r in rows:
        e, where = r["e"], f"{src} line {r['line']}"
        for k in REQUIRED:
            if not e.get(k):
                problems.append(f"{where}: missing {k}")
        i = str(e.get("id") or "")
        if i and not ID.match(i):
            problems.append(f"{where}: id {i!r} is not YYYY-MM-DD_name (lower case letters, digits, _ and -)")
        if e.get("status") and e["status"] not in STATUSES:
            problems.append(f"{where}: status {e['status']!r} is not one of {', '.join(STATUSES)}")
        if e.get("owner") and e["owner"] not in PEOPLE:
            problems.append(f"{where}: owner {e['owner']!r} is not one of {', '.join(PEOPLE)}")
        if i and i in seen:
            problems.append(f"{where}: duplicate id {i} (first on line {seen[i]})")
        seen.setdefault(i, r["line"])
    return problems


def load(path):
    if not os.path.exists(path):
        return [], []
    with open(path, encoding="utf-8") as f:
        rows, problems = parse_text(f.read(), os.path.basename(path))
    return rows, problems + validate(rows, os.path.basename(path))


TIDY_HINT = ("If a merge left an old and a new version of one entry in the file, run "
             "`python tools/exp_registry.py tidy`: it keeps the one with the later `updated`.")


def load_ok(path):
    rows, problems = load(path)
    if problems:
        hint = "\n  " + TIDY_HINT if any("duplicate id" in p for p in problems) else ""
        die("the registry is broken; fix it first:\n  " + "\n  ".join(problems) + hint)
    return rows


def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("".join(r["raw"] + "\n" for r in rows))
    os.replace(tmp, path)


def git(cwd, *args):
    try:
        r = subprocess.run(["git", "-C", cwd] + list(args), capture_output=True, text=True,
                           env=dict(os.environ, GIT_TERMINAL_PROMPT="0"))  # never wait for a password
    except FileNotFoundError:
        return 1, ""
    return r.returncode, r.stdout.strip()


def remote_copies(path):
    """The registry as it stands on every fetched branch: {branch: [entries]}, plus parse problems."""
    here = os.path.dirname(path)
    rc, top = git(here, "rev-parse", "--show-toplevel")
    if rc:
        return {}, ["not inside a git repository: other branches were not read"]
    rel = os.path.relpath(os.path.realpath(path), os.path.realpath(top)).replace(os.sep, "/")
    rc, refs = git(top, "for-each-ref", "--format=%(refname)", "refs/remotes")
    copies, problems = {}, []
    for ref in refs.split():
        if ref.endswith("/HEAD"):
            continue
        rc, text = git(top, "show", f"{ref}:{rel}")
        if rc:
            continue  # that branch has no registry
        name = ref[len("refs/remotes/"):]
        rows, probs = parse_text(text, name)
        copies[name] = [r["e"] for r in rows]
        problems += probs
    return copies, problems


def stamp(e):
    return e.get("updated") or e.get("finished") or e.get("started") or e.get("claimed") or ""


def view(local, copies):
    """Merge the working tree and the branch copies. -> (entries, collisions).

    Same id, same owner: the copy with the latest `updated` wins (one experiment, moving on).
    Same id, different owners, more than one not abandoned: a collision. The earliest `claimed`
    wins; ties go to the owner whose name sorts first.
    """
    by_id = {}
    for src, entries in [("working tree", local)] + sorted(copies.items()):
        for e in entries:
            if e.get("id"):
                by_id.setdefault(e["id"], []).append((src, e))
    out, collisions = [], []
    for i, copies_of in by_id.items():
        latest = {}
        for src, e in copies_of:
            o = e.get("owner") or "?"
            if o not in latest or stamp(e) > stamp(latest[o][1]):
                latest[o] = (src, e)
        order = sorted(latest.values(), key=lambda x: (x[1].get("status") == "abandoned",
                                                       x[1].get("claimed") or "9999", x[1].get("owner") or ""))
        live = [x for x in order if x[1].get("status") != "abandoned"]
        out.append(dict(order[0][1], _src=order[0][0]))
        if len(live) > 1:
            collisions.append((i, live[0], live[1:]))
    out.sort(key=lambda e: (e.get("claimed") or e.get("started") or "", e["id"]))
    return out, collisions


def owner_of(a):
    o = (getattr(a, "owner", None) or os.environ.get("AGENT_OWNER") or "").strip().lower()
    if o not in PEOPLE:
        die("say whose experiment this is: --owner <jack|manni|yuan|arda>, or export AGENT_OWNER=<person>")
    return o


def seeds_of(s):
    if s is None:
        return None
    parts = [p for p in re.split(r"[,\s]+", s.strip()) if p]
    return [int(p) if re.fullmatch(r"-?\d+", p) else p for p in parts]


def find(rows, i):
    for r in rows:
        if r["e"].get("id") == i:
            return r
    die(f"no experiment with id {i} in this branch's registry. `list --remote` shows the other branches.", 1)


def guard(e, a):
    me = owner_of(a)
    if e.get("owner") != me:
        die(f"{e['id']} belongs to {e.get('owner')}; only {e.get('owner')}'s agents change it. Ask on the channel.", 1)


def save(path, rows, r):
    r["e"]["updated"] = now()
    r["raw"] = dump(r["e"])
    write(path, rows)


def cmd_claim(a):
    path = reg_path(a)
    rows = load_ok(path)
    owner = owner_of(a)
    if not ID.match(a.id):
        die(f"id {a.id!r} must be YYYY-MM-DD_name (lower case letters, digits, _ and -), like the results folder")
    here = os.path.dirname(path)
    if not a.no_fetch and git(here, "rev-parse", "--show-toplevel")[0] == 0:
        if git(here, "fetch", "--quiet", "--all")[0]:
            print("exp_registry: warning: `git fetch` failed; other people's newest claims were not seen", file=sys.stderr)
    copies, _ = remote_copies(path)
    entries, _ = view([r["e"] for r in rows], copies)
    for e in entries:
        if e["id"] == a.id:
            die(f"{a.id} is already taken: {e.get('status')} by {e.get('owner')} ({e['_src']}). "
                "Ids are never reused. Pick another name, or ask on the channel.", 1)
    agent = a.agent or (f"{owner}/{os.environ['AGENT_NAME']}" if os.environ.get("AGENT_NAME") else None)
    branch = a.branch or git(here, "rev-parse", "--abbrev-ref", "HEAD")[1] or None
    if branch == "HEAD":  # detached, or no commit yet
        branch = None
    t = now()
    e = {"id": a.id, "title": a.title, "owner": owner, "agent": agent, "status": "claimed", "compute": a.compute,
         "branch": branch, "command": a.command, "commit": None, "seeds": seeds_of(a.seeds), "claimed": t,
         "started": None, "finished": None, "result": None, "notes": a.notes, "updated": t}
    rows.append({"line": 0, "raw": dump(e), "e": e})
    write(path, rows)
    print(f"claimed {a.id} for {owner} at {t}")
    print("next: commit experiments/registry.jsonl alone, push your branch, post the claim on the channel,")
    print("      then `git fetch && python tools/exp_registry.py check --remote`.")
    return 0


def cmd_start(a):
    path = reg_path(a)
    rows = load_ok(path)
    r = find(rows, a.id)
    e = r["e"]
    guard(e, a)
    if e["status"] != "claimed":
        die(f"{a.id} is {e['status']}; only a claimed experiment can start", 1)
    if a.command:
        e["command"] = a.command
    if not e.get("command"):
        die("give the exact command you are about to run: --command '...'", 1)
    e["commit"] = a.commit or git(os.path.dirname(path), "rev-parse", "HEAD")[1] or None
    if a.seeds is not None:
        e["seeds"] = seeds_of(a.seeds)
    if a.compute:
        e["compute"] = a.compute
    e["status"], e["started"] = "running", now()
    save(path, rows, r)
    print(f"{a.id} is running (commit {e['commit']}, seeds {e['seeds']})")
    return 0


def cmd_done(a):
    path = reg_path(a)
    rows = load_ok(path)
    r = find(rows, a.id)
    e = r["e"]
    guard(e, a)
    if e["status"] != "running":
        die(f"{a.id} is {e['status']}; only a running experiment can be done", 1)
    e["result"] = a.result or f"experiments/{a.id}/"
    if a.notes:
        e["notes"] = (e.get("notes") + " " if e.get("notes") else "") + a.notes
    e["status"], e["finished"] = "done", now()
    save(path, rows, r)
    print(f"{a.id} is done; result: {e['result']}")
    return 0


def cmd_abandon(a):
    path = reg_path(a)
    rows = load_ok(path)
    r = find(rows, a.id)
    e = r["e"]
    guard(e, a)
    if e["status"] not in ("claimed", "running"):
        die(f"{a.id} is {e['status']}; nothing to abandon", 1)
    if a.withdraw:
        if e["status"] != "claimed":
            die(f"{a.id} already started; it stays in the registry. Use abandon without --withdraw.", 1)
        rows.remove(r)
        write(path, rows)
        print(f"withdrew the claim on {a.id} ({a.reason}). Post this on the channel.")
        return 0
    e["notes"] = (e.get("notes") + " " if e.get("notes") else "") + "Abandoned: " + a.reason
    e["status"], e["finished"] = "abandoned", now()
    save(path, rows, r)
    print(f"{a.id} is abandoned")
    return 0


def cmd_tidy(a):
    """Repair after a merge. merge=union keeps BOTH versions of a line that one branch changed while
    another branch added lines next to it. Same id and same owner: keep the line with the later
    `updated` (a tie goes to the later line). Two owners on one id are a collision and stay."""
    path = reg_path(a)
    if not os.path.exists(path):
        die(f"no registry file at {path}")
    with open(path, encoding="utf-8") as f:
        rows, problems = parse_text(f.read(), os.path.basename(path))
    if problems:
        die("fix these lines by hand first:\n  " + "\n  ".join(problems))
    keep = {}
    for r in rows:
        key = (r["e"].get("id"), r["e"].get("owner"))
        if key[0] and (key not in keep or stamp(r["e"]) >= stamp(keep[key]["e"])):
            keep[key] = r
    kept = [r for r in rows if not r["e"].get("id") or keep[(r["e"].get("id"), r["e"].get("owner"))] is r]
    dropped = [r for r in rows if not any(r is k for k in kept)]
    if dropped:
        write(path, kept)
    for r in dropped:
        print(f"dropped the older copy of {r['e'].get('id')} "
              f"(line {r['line']}, status {r['e'].get('status')}, updated {stamp(r['e']) or '?'})")
    left = validate(kept, os.path.basename(path))
    if left:
        print("still wrong; fix it by hand or settle it on the channel:\n  " + "\n  ".join(left))
        return 1
    print(f"registry ok: {len(kept)} experiment(s)" + ("" if dropped else ", nothing to tidy"))
    return 0


def collect(a):
    path = reg_path(a)
    rows, problems = load(path)
    copies, more = remote_copies(path) if getattr(a, "remote", False) else ({}, [])
    entries, collisions = view([r["e"] for r in rows], copies)
    return entries, collisions, problems + more


def describe(c):
    i, (wsrc, w), losers = c
    lost = "; ".join(f"{e.get('owner')} (claimed {e.get('claimed')}, {src})" for src, e in losers)
    return (f"COLLISION on {i}: {w.get('owner')} claimed first ({w.get('claimed')}, {wsrc}) and keeps it. "
            f"Must withdraw and post on the channel: {lost}")


def cmd_list(a):
    entries, collisions, problems = collect(a)
    if getattr(a, "status", None):
        entries = [e for e in entries if e.get("status") == a.status]
    if getattr(a, "owner", None):
        entries = [e for e in entries if e.get("owner") == a.owner]
    if getattr(a, "json", False):
        print(json.dumps([{k: v for k, v in e.items() if not k.startswith("_")} for e in entries], indent=1))
    else:
        cols = ("id", "status", "owner", "compute", "branch", "title")
        table = [cols] + [tuple(str(e.get(k) or "-") for k in cols) for e in entries]
        widths = [max(len(row[j]) for row in table) for j in range(len(cols) - 1)]
        for row in table:
            print("  ".join(row[j].ljust(widths[j]) for j in range(len(cols) - 1)) + "  " + row[-1])
        if not entries:
            print("(no experiments)")
    for line in problems + [describe(c) for c in collisions]:
        print("exp_registry: " + line, file=sys.stderr)
    return 0


def cmd_mine(a):
    a.owner = owner_of(a)
    a.status, a.json = None, False
    return cmd_list(a)


def cmd_check(a):
    entries, collisions, problems = collect(a)
    problems += [describe(c) for c in collisions]
    if problems:
        print("\n".join(problems))
        if any("duplicate id" in p for p in problems):
            print(TIDY_HINT)
        return 1
    print(f"registry ok: {len(entries)} experiment(s)" + (", all fetched branches read" if a.remote else ""))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", help="registry file (default: experiments/registry.jsonl, or $EXP_REGISTRY_FILE)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("claim", help="reserve an experiment before you run it")
    c.add_argument("--id", required=True, help="YYYY-MM-DD_name, the name of the results folder")
    c.add_argument("--title", required=True)
    c.add_argument("--compute", required=True, help="where it will run, for example 'Colab T4' or 'Jack's M5'")
    c.add_argument("--owner", help="the human it belongs to (default: $AGENT_OWNER)")
    c.add_argument("--agent", help="<person>/<agent or branch> (default: $AGENT_OWNER/$AGENT_NAME)")
    c.add_argument("--branch", help="default: the current branch")
    c.add_argument("--command")
    c.add_argument("--seeds", help="for example 0,1,2")
    c.add_argument("--notes")
    c.add_argument("--no-fetch", action="store_true", help="do not run git fetch first")
    s = sub.add_parser("start", help="claimed -> running")
    s.add_argument("--id", required=True)
    s.add_argument("--command")
    s.add_argument("--commit", help="default: git rev-parse HEAD")
    s.add_argument("--seeds")
    s.add_argument("--compute")
    s.add_argument("--owner")
    d = sub.add_parser("done", help="running -> done")
    d.add_argument("--id", required=True)
    d.add_argument("--result", help="default: experiments/<id>/")
    d.add_argument("--notes")
    d.add_argument("--owner")
    x = sub.add_parser("abandon", help="claimed or running -> abandoned")
    x.add_argument("--id", required=True)
    x.add_argument("--reason", required=True)
    x.add_argument("--withdraw", action="store_true", help="remove a claim that never started (a lost claim)")
    x.add_argument("--owner")
    li = sub.add_parser("list", help="show the registry")
    li.add_argument("--status", choices=STATUSES)
    li.add_argument("--owner", choices=PEOPLE)
    li.add_argument("--remote", action="store_true", help="also read every fetched branch")
    li.add_argument("--json", action="store_true")
    m = sub.add_parser("mine", help="show your experiments")
    m.add_argument("--owner")
    m.add_argument("--remote", action="store_true")
    k = sub.add_parser("check", help="validate the file; with --remote also look for collisions")
    k.add_argument("--remote", action="store_true")
    sub.add_parser("tidy", help="after a merge: drop the older copy of an entry that is in the file twice")
    a = ap.parse_args(argv)
    return {"claim": cmd_claim, "start": cmd_start, "done": cmd_done, "abandon": cmd_abandon,
            "list": cmd_list, "mine": cmd_mine, "check": cmd_check, "tidy": cmd_tidy}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
