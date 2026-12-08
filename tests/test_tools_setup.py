"""tools/setup_github.sh against a fake `gh`: labels, the channel issue, running it twice. No network."""
import json
import os
import re
import shutil
import stat
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNSET = {"repo": "flhkl1/in-context-learning", "channel_issue": None}

FAKE_GH = r'''#!%s
import json, os, sys
d, a = os.environ["FAKE_GH_DIR"], sys.argv[1:]
sp = os.path.join(d, "state.json")
st = json.load(open(sp)) if os.path.exists(sp) else {"labels": {}, "issues": []}
if a[:2] == ["auth", "status"]:
    sys.exit(1 if os.environ.get("FAKE_GH_AUTH") == "no" else 0)
if a[:2] == ["label", "create"]:
    assert "--force" in a and a[3] == "-R"
    st["labels"][a[2]] = [a[a.index("--color") + 1], a[a.index("--description") + 1]]
elif a[:2] == ["issue", "list"]:
    print(json.dumps([{"number": i["number"], "title": i["title"], "labels": [{"name": l} for l in i["labels"]]} for i in st["issues"]]))
elif a[:2] == ["issue", "create"]:
    n = 41 + len(st["issues"]) + 1
    st["issues"].append({"number": n, "title": a[a.index("--title") + 1], "labels": [a[a.index("--label") + 1]],
                         "body": open(a[a.index("--body-file") + 1]).read()})
    print("https://github.com/%%s/issues/%%d" %% (a[a.index("-R") + 1], n))
else:
    sys.stderr.write("fake gh: unexpected %%r\n" %% (a,)); sys.exit(1)
json.dump(st, open(sp, "w"))
''' % sys.executable


class Repo:
    def __init__(self, tmp):
        self.tmp, self.dir = tmp, tmp / "repo"
        (self.dir / "tools").mkdir(parents=True)
        shutil.copy(os.path.join(ROOT, "tools", "setup_github.sh"), self.dir / "tools")
        shutil.copytree(os.path.join(ROOT, ".agents"), self.dir / ".agents", ignore=shutil.ignore_patterns("state*.json"))
        self.conf = self.dir / ".agents" / "channel.json"
        self.conf.write_text(json.dumps(UNSET))                 # as it is before the issue exists
        (tmp / "bin").mkdir()
        gh = tmp / "bin" / "gh"
        gh.write_text(FAKE_GH)
        gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
        self.env = dict(os.environ, PATH=str(tmp / "bin") + os.pathsep + os.environ["PATH"], FAKE_GH_DIR=str(tmp))
        self.env.pop("DRY_RUN", None)

    def run(self, **extra):
        return subprocess.run(["bash", "tools/setup_github.sh"], cwd=self.dir, env={**self.env, **extra}, capture_output=True, text=True)

    def github(self):
        p = self.tmp / "state.json"
        return json.loads(p.read_text()) if p.exists() else None


@pytest.fixture
def repo(tmp_path):
    return Repo(tmp_path)


def test_plan_has_the_label_taxonomy():
    plan = json.load(open(os.path.join(ROOT, ".agents", "github_setup.json")))
    names = [l["name"] for l in plan["labels"]]
    assert len(set(n.lower() for n in names)) == len(names)
    assert all(re.fullmatch(r"[0-9A-Fa-f]{6}", l["color"]) and 0 < len(l["description"]) <= 100 for l in plan["labels"])
    want = (["type: " + t for t in ("experiment", "feature", "paper", "infra", "docs", "bug")]
            + ["area: " + a for a in ("testbed", "learner", "retriever", "labels", "oracle", "paper", "vla")]
            + ["P0: critical", "P1: high", "P2: medium", "P3: low", "agent: claude", "agent-channel"]
            + ["owner: " + o for o in ("jack", "manni", "yuan", "arda")])
    assert set(want) <= set(names) and any(n.startswith("status: ") for n in names)
    assert plan["channel_issue"]["title"] and "docs/AGENT_CHANNEL.md" in plan["channel_issue"]["body"]


def test_dry_run_changes_nothing(repo):
    out = repo.run(DRY_RUN="1")
    assert out.returncode == 0, out.stderr
    assert "would create the issue" in out.stdout
    assert (repo.github() or {"labels": {}, "issues": []}) == {"labels": {}, "issues": []}   # it only listed issues
    assert json.loads(repo.conf.read_text()) == UNSET


def test_creates_labels_and_the_issue_once(repo):
    out = repo.run()
    assert out.returncode == 0, out.stderr
    plan = json.load(open(repo.dir / ".agents" / "github_setup.json"))
    gh = repo.github()
    assert set(gh["labels"]) == {l["name"] for l in plan["labels"]} and len(gh["issues"]) == 1
    assert gh["labels"]["owner: yuan"] == ["BFDADC", "Yuan and Yuan's agents"]
    assert gh["issues"][0]["labels"] == ["agent-channel"]
    assert "FROM: <person>/<agent or branch> -> TO: <person | all> | RE: #N" in gh["issues"][0]["body"]
    assert json.loads(repo.conf.read_text()) == {"repo": "flhkl1/in-context-learning", "channel_issue": 42}

    again = repo.run()                                           # the number is in channel.json: nothing new
    assert again.returncode == 0 and "already set" in again.stdout and len(repo.github()["issues"]) == 1

    repo.conf.write_text(json.dumps(UNSET))                      # a clone that has not pulled the number yet
    third = repo.run()
    assert third.returncode == 0 and "found the existing channel issue: #42" in third.stdout
    assert len(repo.github()["issues"]) == 1
    assert json.loads(repo.conf.read_text())["channel_issue"] == 42


def test_stops_when_gh_is_not_logged_in(repo):
    out = repo.run(FAKE_GH_AUTH="no")
    assert out.returncode == 1 and "gh auth login" in out.stderr
    assert repo.github() is None and json.loads(repo.conf.read_text()) == UNSET
