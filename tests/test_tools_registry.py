"""tools/exp_registry.py: claim / start / done flow, collisions, JSONL integrity. No torch, no network."""
import importlib.util
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "exp_registry.py")

spec = importlib.util.spec_from_file_location("exp_registry", TOOL)
reg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reg)

GIT_ENV = {"GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "test@example.invalid", "GIT_COMMITTER_NAME": "test",
           "GIT_COMMITTER_EMAIL": "test@example.invalid", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}


class Reg:
    def __init__(self, path):
        self.path = path
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("AGENT_", "EXP_REGISTRY"))}
        self.env.update(GIT_ENV, EXP_REGISTRY_FILE=str(path))

    def run(self, *args, who=None, at=None, name=None):
        env = dict(self.env)
        if who:
            env["AGENT_OWNER"] = who
        if name:
            env["AGENT_NAME"] = name
        if at:
            env["EXP_REGISTRY_NOW"] = at
        return subprocess.run([sys.executable, TOOL, *args], capture_output=True, text=True, env=env)

    def entries(self):
        return [json.loads(x) for x in self.path.read_text().splitlines() if x.strip()]

    def git(self, *args):
        top = str(self.path.parent.parent)                       # the repository root: the parent of experiments/
        r = subprocess.run(["git", "-C", top, *args], capture_output=True, text=True, env=self.env)
        assert r.returncode == 0, (args, r.stdout, r.stderr)
        return r.stdout.strip()


@pytest.fixture
def r(tmp_path):
    return Reg(tmp_path / "experiments" / "registry.jsonl")


CLAIM = ["claim", "--id", "2026-12-08_complements", "--title", "Memories that only help together", "--compute", "Colab T4"]


def test_claim_start_done_flow(r):
    out = r.run(*CLAIM, "--seeds", "0,1,2", who="manni", name="v2-utility", at="2026-12-08T03:00:00Z")
    assert out.returncode == 0, out.stderr
    (e,) = r.entries()
    assert (e["id"], e["owner"], e["agent"], e["status"]) == ("2026-12-08_complements", "manni", "manni/v2-utility", "claimed")
    assert e["claimed"] == "2026-12-08T03:00:00Z" and e["seeds"] == [0, 1, 2] and e["started"] is None
    assert list(e) == reg.FIELDS

    no_command = r.run("start", "--id", e["id"], who="manni")
    assert no_command.returncode == 1 and "--command" in no_command.stderr
    out = r.run("start", "--id", e["id"], "--command", "python scripts/make_data.py --seed 0", "--commit", "abc1234",
                who="manni", at="2026-12-08T03:10:00Z")
    assert out.returncode == 0, out.stderr
    (e,) = r.entries()
    assert (e["status"], e["started"], e["commit"], e["finished"]) == ("running", "2026-12-08T03:10:00Z", "abc1234", None)
    assert r.run("start", "--id", e["id"], "--command", "x", who="manni").returncode == 1     # already running

    out = r.run("done", "--id", e["id"], "--notes", "utility +3.1", who="manni", at="2026-12-08T09:00:00Z")
    assert out.returncode == 0, out.stderr
    (e,) = r.entries()
    assert (e["status"], e["finished"], e["result"]) == ("done", "2026-12-08T09:00:00Z", "experiments/2026-12-08_complements/")
    assert e["updated"] == "2026-12-08T09:00:00Z" and e["notes"] == "utility +3.1"
    assert r.run("done", "--id", e["id"], who="manni").returncode == 1                       # final
    assert r.run("abandon", "--id", e["id"], "--reason", "x", who="manni").returncode == 1
    assert r.run("check").returncode == 0


def test_second_claim_of_the_same_id_is_refused(r):
    assert r.run(*CLAIM, who="manni", at="2026-12-08T03:00:00Z").returncode == 0
    before = r.path.read_text()
    out = r.run(*CLAIM, who="yuan", at="2026-12-08T03:00:05Z")
    assert out.returncode == 1 and "already taken" in out.stderr and "manni" in out.stderr
    assert r.path.read_text() == before
    assert r.run(*CLAIM, who="manni").returncode == 1                                         # not even the owner
    other = [c if c != "2026-12-08_complements" else "2026-12-08_oracle_seed3" for c in CLAIM]
    assert r.run(*other, who="yuan", at="2026-12-08T03:01:00Z").returncode == 0
    assert [e["owner"] for e in r.entries()] == ["manni", "yuan"]


def test_only_the_owner_changes_an_entry(r):
    assert r.run(*CLAIM, who="manni").returncode == 0
    before = r.path.read_text()
    for args in (["start", "--id", "2026-12-08_complements", "--command", "x"],
                 ["abandon", "--id", "2026-12-08_complements", "--reason", "mine now"],
                 ["abandon", "--id", "2026-12-08_complements", "--reason", "mine now", "--withdraw"]):
        out = r.run(*args, who="yuan")
        assert out.returncode == 1 and "belongs to manni" in out.stderr
    assert r.run("start", "--id", "2026-12-08_complements", "--command", "x").returncode == 2  # no identity at all
    assert r.path.read_text() == before


@pytest.mark.parametrize("bad", ["complements", "2026-12-08", "2026-12-08_Complements", "2026-12-08 complements", "08-12-2026_x"])
def test_bad_id_is_refused(r, bad):
    args = [c if c != "2026-12-08_complements" else bad for c in CLAIM]
    assert r.run(*args, who="manni").returncode == 2
    assert not r.path.exists()


def test_abandon_keeps_the_line_and_withdraw_removes_a_claim(r):
    a = [c if c != "2026-12-08_complements" else "2026-12-08_a" for c in CLAIM]
    b = [c if c != "2026-12-08_complements" else "2026-12-08_b" for c in CLAIM]
    assert r.run(*a, who="arda").returncode == 0 and r.run(*b, who="arda").returncode == 0
    assert r.run("start", "--id", "2026-12-08_a", "--command", "x", "--commit", "abc", who="arda").returncode == 0
    assert r.run("abandon", "--id", "2026-12-08_a", "--reason", "x", "--withdraw", who="arda").returncode == 1  # it ran: it stays
    assert r.run("abandon", "--id", "2026-12-08_a", "--reason", "Colab quota ran out", who="arda", at="2026-12-08T04:00:00Z").returncode == 0
    assert r.run("abandon", "--id", "2026-12-08_b", "--reason", "lost claim to yuan", "--withdraw", who="arda").returncode == 0
    (e,) = r.entries()
    assert (e["id"], e["status"], e["finished"]) == ("2026-12-08_a", "abandoned", "2026-12-08T04:00:00Z")
    assert "Colab quota ran out" in e["notes"]
    assert r.run("check").returncode == 0


def test_jsonl_integrity(r):
    hand = '{"id":"2026-12-01_hand","title":"written by hand","owner":"jack","status":"done","extra":1}'
    r.path.parent.mkdir(parents=True)
    r.path.write_text(hand + "\n")
    assert r.run(*CLAIM, who="manni").returncode == 0
    assert r.run("start", "--id", "2026-12-08_complements", "--command", "python x.py  --flag 'a b'", "--commit", "abc", who="manni").returncode == 0
    text = r.path.read_text()
    lines = text.splitlines()
    assert text.endswith("\n") and len(lines) == 2 and lines[0] == hand          # untouched lines stay byte-identical
    assert json.loads(lines[1])["command"] == "python x.py  --flag 'a b'"
    assert r.run("check").returncode == 0
    listed = json.loads(r.run("list", "--json").stdout)
    assert [e["id"] for e in listed] == ["2026-12-01_hand", "2026-12-08_complements"]
    assert "2026-12-01_hand" in r.run("mine", who="jack").stdout and "complements" not in r.run("mine", who="jack").stdout
    assert [e["id"] for e in json.loads(r.run("list", "--json", "--status", "running").stdout)] == ["2026-12-08_complements"]

    for broken, word in ((lines[1], "duplicate id"), ("not json", "not JSON"), ('{"id":"2026-12-09_x","title":"t","owner":"bob","status":"claimed"}', "owner"),
                         ('{"id":"2026-12-09_x","title":"t","owner":"jack","status":"paused"}', "status"), ('{"id":"2026-12-09_x","owner":"jack","status":"done"}', "missing title")):
        r.path.write_text(text + broken + "\n")
        out = r.run("check")
        assert out.returncode == 1 and word in out.stdout, (broken, out.stdout)
        refused = r.run("done", "--id", "2026-12-08_complements", who="manni")       # nothing is written to a broken file
        assert refused.returncode == 2 and r.path.read_text() == text + broken + "\n"


def test_view_rules():
    a = {"id": "2026-12-08_x", "owner": "yuan", "status": "claimed", "claimed": "2026-12-08T03:00:00Z", "updated": "2026-12-08T03:00:00Z"}
    b = dict(a, owner="arda")
    later = dict(a, status="running", updated="2026-12-08T05:00:00Z")
    entries, collisions = reg.view([a], {"origin/yuan/x": [later]})
    assert collisions == [] and entries[0]["status"] == "running"                # same owner: the newest copy
    entries, collisions = reg.view([a], {"origin/arda/x": [b]})
    assert collisions[0][1][1]["owner"] == "arda" and entries[0]["owner"] == "arda"   # tie: name order
    entries, collisions = reg.view([a], {"origin/arda/x": [dict(b, claimed="2026-12-08T03:00:01Z")]})
    assert collisions[0][1][1]["owner"] == "yuan" and [e["owner"] for _, e in collisions[0][2]] == ["arda"]
    entries, collisions = reg.view([a], {"origin/arda/x": [dict(b, status="abandoned", claimed="2026-12-08T01:00:00Z")]})
    assert collisions == [] and entries[0]["owner"] == "yuan"                    # an abandoned copy does not collide


def test_simultaneous_claims_on_two_branches(tmp_path):
    """Manni and Yuan claim the same id within seconds, each on their own branch."""
    repo = tmp_path / "repo"
    r = Reg(repo / "experiments" / "registry.jsonl")
    (repo / "experiments").mkdir(parents=True)
    r.git("init", "-q")
    assert r.run(*CLAIM, "--no-fetch", who="manni", at="2026-12-08T03:00:00Z").returncode == 0
    r.git("add", "-A")
    r.git("commit", "-q", "-m", "claim")
    r.git("update-ref", "refs/remotes/origin/manni/complements", "HEAD")           # Manni pushed her branch
    r.path.write_text("")                                                           # Yuan's branch: no such line
    seen = r.run(*CLAIM, "--no-fetch", who="yuan", at="2026-12-08T03:00:07Z")
    assert seen.returncode == 1 and "claimed by manni (origin/manni/complements)" in seen.stderr   # fetched in time: refused
    assert r.path.read_text() == ""

    lone = Reg(tmp_path / "elsewhere" / "experiments" / "registry.jsonl")           # not fetched in time: both claim
    assert lone.run(*CLAIM, who="yuan", at="2026-12-08T03:00:07Z").returncode == 0
    r.path.write_text(lone.path.read_text())
    assert r.run("check").returncode == 0                                           # his own file alone looks fine
    out = r.run("check", "--remote")
    assert out.returncode == 1, out.stdout
    assert "COLLISION on 2026-12-08_complements: manni claimed first" in out.stdout and "Must withdraw" in out.stdout and "yuan" in out.stdout
    listed = r.run("list", "--remote")
    assert "manni" in listed.stdout and "COLLISION" in listed.stderr
    assert r.run("abandon", "--id", "2026-12-08_complements", "--reason", "lost claim to manni", "--withdraw", who="yuan").returncode == 0
    out = r.run("check", "--remote")
    assert out.returncode == 0 and "1 experiment(s)" in out.stdout


def test_union_merge_keeps_both_appended_lines(tmp_path):
    """.gitattributes sets merge=union for the registry: two branches that each append a line merge cleanly."""
    repo = tmp_path / "repo"
    r = Reg(repo / "experiments" / "registry.jsonl")
    (repo / "experiments").mkdir(parents=True)
    r.git("init", "-q", "-b", "main")
    (repo / ".gitattributes").write_text(open(os.path.join(ROOT, ".gitattributes")).read())
    base = [c if c != "2026-12-08_complements" else "2026-12-07_base" for c in CLAIM]
    assert r.run(*base, "--no-fetch", who="jack").returncode == 0
    r.git("add", "-A")
    r.git("commit", "-q", "-m", "base")
    for person, name in (("manni", "2026-12-08_a"), ("yuan", "2026-12-08_b")):
        r.git("checkout", "-q", "-b", f"{person}/exp", "main")
        claim = [c if c != "2026-12-08_complements" else name for c in CLAIM]
        assert r.run(*claim, "--no-fetch", who=person).returncode == 0
        r.git("commit", "-q", "-am", f"claim {name}")
    r.git("checkout", "-q", "main")
    r.git("merge", "-q", "--no-edit", "manni/exp")
    r.git("merge", "-q", "--no-edit", "yuan/exp")                                    # would conflict without merge=union
    assert sorted(e["id"] for e in r.entries()) == ["2026-12-07_base", "2026-12-08_a", "2026-12-08_b"]
    assert r.run("check").returncode == 0


def test_tidy_keeps_the_later_copy_of_an_entry(r):
    """merge=union can leave the old AND the new version of a line that one branch changed while another
    branch appended next to it (seen with real merges). check reports it; tidy keeps the later `updated`."""
    assert r.run(*CLAIM, "--no-fetch", who="manni", at="2026-12-08T03:00:00Z").returncode == 0
    old = r.path.read_text()
    assert r.run("start", "--id", "2026-12-08_complements", "--command", "python x.py", "--commit", "abc1234",
                 who="manni", at="2026-12-08T04:00:00Z").returncode == 0
    new = r.path.read_text()
    other = [c if c != "2026-12-08_complements" else "2026-12-09_other" for c in CLAIM]
    for first, second in ((old, new), (new, old)):
        r.path.write_text(first + second)
        assert r.run(*other, "--no-fetch", who="yuan").returncode == 2             # refused while the file is broken
        out = r.run("check")
        assert out.returncode == 1 and "duplicate id" in out.stdout and "tidy" in out.stdout
        out = r.run("tidy")
        assert out.returncode == 0 and "dropped the older copy" in out.stdout, out.stdout + out.stderr
        assert r.path.read_text() == new
        assert r.run("check").returncode == 0 and "nothing to tidy" in r.run("tidy").stdout
    # two owners on one id are a collision, not a stale copy: tidy leaves both lines and says so
    theirs = json.loads(old) | {"owner": "yuan"}
    r.path.write_text(new + json.dumps(theirs) + "\n")
    out = r.run("tidy")
    assert out.returncode == 1 and "duplicate id" in out.stdout and len(r.entries()) == 2


def test_committed_registry():
    out = subprocess.run([sys.executable, TOOL, "check"], capture_output=True, text=True,
                         env={k: v for k, v in os.environ.items() if not k.startswith("EXP_REGISTRY")})
    assert out.returncode == 0, out.stdout + out.stderr
    rows, problems = reg.load(os.path.join(ROOT, "experiments", "registry.jsonl"))
    assert problems == []
    first = {x["e"]["id"]: x["e"] for x in rows}["2026-12-07_tableworld"]
    assert first["owner"] == "jack" and first["branch"] == "claude/vla-tasks-experiment"
