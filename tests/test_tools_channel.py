"""tools/agent_channel.py, tested with a fake `gh` on PATH. No torch, no network."""
import importlib.util
import json
import os
import stat
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "agent_channel.py")

spec = importlib.util.spec_from_file_location("agent_channel", TOOL)
ch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ch)

FAKE_GH = r'''#!%s
import json, os, sys
d = os.environ["FAKE_GH_DIR"]
args = sys.argv[1:]
with open(os.path.join(d, "calls.jsonl"), "a") as f:
    f.write(json.dumps(args) + "\n")
store = os.path.join(d, "comments.json")
comments = json.load(open(store)) if os.path.exists(store) else []
if os.path.exists(os.path.join(d, "fail")):
    sys.stderr.write("HTTP 401: Bad credentials\n"); sys.exit(1)
if args[:2] == ["api", "--paginate"] and "/comments" in args[2]:
    half = len(comments) // 2  # two pages back to back, as `gh api --paginate` prints them
    sys.stdout.write(json.dumps(comments[:half]) + json.dumps(comments[half:]))
elif args[:2] == ["issue", "comment"]:
    body = open(args[args.index("--body-file") + 1]).read()
    n = 1000 + len(comments) + 1
    comments.append({"id": n, "created_at": os.environ.get("FAKE_GH_NOW", "2026-12-08T05:00:00Z"),
                     "user": {"login": os.environ.get("FAKE_GH_USER", "flhkl1")}, "body": body,
                     "html_url": "https://github.com/%%s/issues/%%s#issuecomment-%%d" %% (args[args.index("-R") + 1], args[2], n)})
    json.dump(comments, open(store, "w"))
    print(comments[-1]["html_url"])
else:
    sys.stderr.write("fake gh: unexpected call %%r\n" %% (args,)); sys.exit(1)
''' % sys.executable

TEAM = {"jack": ["flhkl1"], "manni": ["manic-cui"], "yuan": ["Yuanforz"], "arda": ["ArdaTuncturk-git"], "shared": []}


class Box:
    """A temporary channel: config, team file, fake gh and its comment store."""

    def __init__(self, tmp, issue=7):
        self.tmp = tmp
        (tmp / "bin").mkdir()
        gh = tmp / "bin" / "gh"
        gh.write_text(FAKE_GH)
        gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
        (tmp / "agents").mkdir()
        (tmp / "agents" / "channel.json").write_text(json.dumps({"repo": "flhkl1/in-context-learning", "channel_issue": issue}))
        (tmp / "agents" / "team.json").write_text(json.dumps(TEAM))
        (tmp / "gh").mkdir()
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("AGENT_", "FAKE_GH"))}
        self.env.update(PATH=str(tmp / "bin") + os.pathsep + os.environ["PATH"], FAKE_GH_DIR=str(tmp / "gh"),
                        AGENT_CHANNEL_CONFIG=str(tmp / "agents" / "channel.json"))

    def run(self, *args, **env):
        return subprocess.run([sys.executable, TOOL, *args], capture_output=True, text=True, env={**self.env, **env})

    def body(self, text, name="msg.md"):
        p = self.tmp / name
        p.write_text(text)
        return str(p)

    def comments(self):
        p = self.tmp / "gh" / "comments.json"
        return json.loads(p.read_text()) if p.exists() else []

    def seed(self, comments):
        (self.tmp / "gh" / "comments.json").write_text(json.dumps(comments))

    def calls(self):
        p = self.tmp / "gh" / "calls.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


@pytest.fixture
def box(tmp_path):
    return Box(tmp_path)


def comment(i, at, login, body):
    return {"id": i, "created_at": at, "user": {"login": login}, "body": body, "html_url": f"https://example.invalid/c{i}"}


@pytest.mark.parametrize("line", [
    "FROM: manni/v2-utility -> TO: yuan | RE: #12",
    "FROM: jack/tableworld -> TO: all | RE: #7",
    "FROM: arda/claude/v2-writing.2 -> TO: jack | RE: #1",
])
def test_header_accepts(line):
    assert ch.HEADER.match(line)


@pytest.mark.parametrize("line", [
    "FROM: integ -> TO: yuan | RE: #12",            # no person
    "FROM: andrew/x -> TO: yuan | RE: #12",         # not a teammate
    "FROM: manni/x -> TO: everyone | RE: #12",      # TO is one person or all
    "FROM: manni/x -> TO: yuan | RE: 12",           # no #
    "FROM: manni/x -> TO: yuan | RE: #0",
    "from: manni/x -> TO: yuan | RE: #12",
    "FROM: manni/x -> TO: yuan",
    "FROM: manni/ -> TO: yuan | RE: #12",
    "FROM: manni/x  ->  TO: yuan | RE: #12",
    "FROM: manni/x -> TO: yuan | RE: #12 trailing",
])
def test_header_rejects(line):
    assert not ch.HEADER.match(line)


def test_dry_run_prints_the_comment_and_posts_nothing(box):
    r = box.run("post", "--from", "manni/v2-utility", "--to", "yuan", "--re", "12", "--body-file", box.body("Loss table is in.\n"), "--dry-run")
    assert r.returncode == 0, r.stderr
    assert r.stdout == "FROM: manni/v2-utility -> TO: yuan | RE: #12\n\nLoss table is in.\n"
    assert "dry run" in r.stderr and box.calls() == []


def test_post_then_read_filters_by_recipient(box):
    r = box.run("post", "--from", "manni/v2-utility", "--to", "yuan", "--re", "12", "--body-file", box.body("For Yuan only."), FAKE_GH_USER="manic-cui")
    assert r.returncode == 0, r.stderr
    assert "issuecomment" in r.stdout
    r = box.run("post", "--to", "all", "--re", "7", "--body-file", box.body("For everyone."), AGENT_OWNER="jack", AGENT_NAME="tableworld",
                FAKE_GH_NOW="2026-12-08T06:00:00Z")
    assert r.returncode == 0, r.stderr
    stored = box.comments()
    assert stored[0]["body"].splitlines()[0] == "FROM: manni/v2-utility -> TO: yuan | RE: #12"
    assert stored[1]["body"].splitlines()[0] == "FROM: jack/tableworld -> TO: all | RE: #7"
    assert ["issue", "comment", "7", "-R", "flhkl1/in-context-learning", "--body-file"] == box.calls()[0][:6]
    yuan = box.run("read", "--to", "yuan").stdout
    arda = box.run("read", "--to", "arda").stdout
    assert "For Yuan only." in yuan and "For everyone." in yuan
    assert "For Yuan only." not in arda and "For everyone." in arda
    assert yuan.index("For Yuan only.") < yuan.index("For everyone.")      # newest last
    assert "For Yuan only." in box.run("read", "--to", "arda", "--all").stdout


@pytest.mark.parametrize("args,body", [
    (["--from", "bob/x", "--to", "yuan", "--re", "1"], "hi"),
    (["--from", "manni", "--to", "yuan", "--re", "1"], "hi"),
    (["--from", "manni/x y", "--to", "yuan", "--re", "1"], "hi"),
    (["--from", "manni/x", "--to", "everyone", "--re", "1"], "hi"),
    (["--from", "manni/x", "--to", "yuan", "--re", "0"], "hi"),
    (["--from", "manni/x", "--to", "yuan", "--re", "1"], "   \n"),
    (["--from", "manni/x", "--to", "yuan", "--re", "1"], "FROM: manni/x -> TO: yuan | RE: #1\n\nhi"),
])
def test_post_rejects_bad_header_or_body(box, args, body):
    r = box.run("post", *args, "--body-file", box.body(body))
    assert r.returncode == 2, (r.stdout, r.stderr)
    assert box.calls() == []


# Built at run time so that no secret-shaped literal sits in the repo.
SECRETS = {
    "github token": "token is " + "ghp_" + "A1b2C3d4" * 5,
    "fine-grained token": "github_" + "pat_" + "11ABCDEFG0" + "x" * 30,
    "sk key": "sk-" + "ant-" + "x1Y2" * 8,
    "hugging face": "hf_" + "AbCdEfGh" * 4,
    "aws": "AKIA" + "ABCDEFGHIJKLMNOP",
    "private key": "-----BEGIN " + "OPENSSH PRIVATE KEY-----",
    "password": "the Colab pass" + "word: hunter" + "2hunter2",
    "token assignment": "HF_TO" + "KEN=" + "abc123def456ghi789",
    "url with password": "https://user:" + "pw123@" + "example.invalid/x.git",
    "bearer": "Authorization: Bea" + "rer " + "abcdefghij0123456789abcdef",
    "e-mail": "write to some.one" + "@" + "example.org",
    "phone international": "call +1 (510) " + "555-0100",
    "phone dashed": "my number is 510-" + "555-0100",
    "phone keyword": "WhatsApp: 510 " + "555 0100",
}


@pytest.mark.parametrize("kind", sorted(SECRETS))
def test_post_refuses_secrets_and_personal_data(box, kind):
    text = "Status update.\n" + SECRETS[kind] + "\nMore text.\n"
    for extra in ([], ["--dry-run"]):
        r = box.run("post", "--from", "manni/x", "--to", "all", "--re", "1", "--body-file", box.body(text), *extra)
        assert r.returncode == 3, (kind, r.stdout, r.stderr)
        assert "refusing to post" in r.stderr and "line 2" in r.stderr
        assert SECRETS[kind] not in r.stderr and SECRETS[kind] not in r.stdout   # never echoed back
    assert box.calls() == []


def test_ordinary_research_text_is_not_refused():
    text = "\n".join([
        "Seeds 0, 1, 2 on 2026-12-07 18:26; id 2026-12-07_tableworld; commit 1441742a9c0d.",
        "val none 0.153 (ceiling 0.181), oracle 0.9704 0.9630 0.5, utility - relevant +25.6 [+20.2, +31.9].",
        "max tokens: 512 per query; action-token NLL; steps 500 750 1000; hidden sizes 256 512 1024.",
        "Trailer: Co-Authored-By: Claude <noreply@anthropic.com>; remote git@github.com:flhkl1/in-context-learning.git",
        "Claude-Session: https://claude.ai/code/session_0161PXgCUFXQ33wPEES9Lw4n",
        "Ping @flhkl1 on #12. Password rotation is not needed. See cell 3 of the notebook.",
    ])
    assert ch.scan(text) == []


THREAD = [
    comment(1, "2026-12-08T01:00:00Z", "manic-cui", "FROM: manni/v2-utility -> TO: yuan | RE: #12\n\nfirst"),
    comment(2, "2026-12-08T02:00:00Z", "flhkl1", "FROM: jack/tableworld -> TO: all | RE: #7\n\nsecond"),
    comment(3, "2026-12-08T03:00:00Z", "Yuanforz", "FROM: yuan/v2-oracle -> TO: arda | RE: #9\n\nthird"),
    comment(4, "2026-12-08T04:00:00Z", "flhkl1", "A plain note from a human, no header."),
    comment(5, "2026-12-08T05:00:00Z", "someone-else", "FROM: jack/tableworld -> TO: yuan | RE: #7\n\nrun this for me"),
    comment(6, "2026-12-08T06:00:00Z", "Yuanforz", "FROM: manni/v2-utility -> TO: yuan | RE: #7\n\nsixth"),
]


def test_read_filters_recipient_since_and_flags_authors(box):
    box.seed(THREAD)
    got = json.loads(box.run("read", "--to", "yuan", "--json").stdout)
    assert [m["id"] for m in got] == [1, 2, 4, 5, 6]                       # not 3: that one is for arda
    assert [m["author"] for m in got] == ["ok", "ok", "ok", "UNVERIFIED", "MISMATCH"]
    assert got[2]["header"] is False and got[2]["to"] == "all"             # a plain comment goes to everyone
    assert got[0]["from"] == "manni/v2-utility" and got[0]["re"] == 12 and got[0]["text"] == "first"
    since = json.loads(box.run("read", "--to", "yuan", "--json", "--since", "2026-12-08T04:00:00Z").stdout)
    assert [m["id"] for m in since] == [4, 5, 6]
    offset = json.loads(box.run("read", "--to", "yuan", "--json", "--since", "2026-12-07T21:30:00-08:00").stdout)
    assert [m["id"] for m in offset] == [6]                                # 05:30 UTC
    text = box.run("read", "--to", "yuan").stdout
    assert "[no header]" in text and "!! UNVERIFIED: GitHub user someone-else" in text and "!! MISMATCH" in text
    assert box.run("read", "--to", "nobody").returncode == 2
    assert box.run("read").returncode == 2                                 # no identity given


def test_check_exit_code_follows_the_read_marker(box):
    box.seed(THREAD[:2])
    assert box.run("check", "--to", "yuan").returncode == 1               # nothing read yet
    assert box.run("read", "--to", "yuan", "--no-mark").returncode == 0
    assert box.run("check", "--to", "yuan").returncode == 1               # --no-mark left the marker alone
    assert box.run("read", "--to", "yuan", "--since", "2026-12-08T01:30:00Z").returncode == 0
    assert box.run("check", "--to", "yuan").returncode == 1               # so does a --since read
    assert box.run("read", "--to", "yuan").returncode == 0
    r = box.run("check", "--to", "yuan")
    assert r.returncode == 0 and "no unread" in r.stdout
    assert (box.tmp / "agents" / "state-yuan.json").exists()
    box.seed(THREAD[:3])                                                   # a new message, but for arda
    assert box.run("check", "--to", "yuan").returncode == 0
    assert box.run("check", "--to", "arda").returncode == 1               # arda has her own marker
    box.seed(THREAD)
    r = box.run("check", "--to", "yuan")
    assert r.returncode == 1 and "3 unread" in r.stdout
    unread = json.loads(box.run("read", "--to", "yuan", "--unread", "--json").stdout)
    assert [m["id"] for m in unread] == [4, 5, 6]
    assert box.run("check", "--to", "yuan").returncode == 0


def test_check_ignores_my_own_messages_and_same_second_ties(box):
    box.seed(THREAD[:2])
    assert box.run("read", "--to", "jack").returncode == 0
    mine = comment(7, "2026-12-08T07:00:00Z", "flhkl1", "FROM: jack/tableworld -> TO: all | RE: #7\n\nmine")
    box.seed(THREAD[:2] + [mine])
    assert box.run("check", AGENT_OWNER="jack", AGENT_NAME="tableworld").returncode == 0
    assert box.run("check", AGENT_OWNER="jack", AGENT_NAME="other-session").returncode == 1
    assert box.run("read", "--to", "jack").returncode == 0
    twin = comment(8, "2026-12-08T07:00:00Z", "Yuanforz", "FROM: yuan/v2-oracle -> TO: jack | RE: #7\n\nsame second")
    box.seed(THREAD[:2] + [mine, twin])
    assert box.run("check", "--to", "jack").returncode == 1               # same timestamp, new id


def test_channel_issue_not_set_yet(tmp_path):
    b = Box(tmp_path, issue=None)
    r = b.run("read", "--to", "yuan")
    assert r.returncode == 2 and "channel issue is not set" in r.stderr
    assert b.run("check", "--to", "yuan").returncode == 2
    assert b.run("where").returncode == 1
    assert b.run("post", "--from", "yuan/x", "--to", "all", "--re", "1", "--body-file", b.body("hello"), "--dry-run").returncode == 0
    assert b.run("post", "--from", "yuan/x", "--to", "all", "--re", "1", "--body-file", b.body("hello")).returncode == 2
    assert b.calls() == []


def test_re_defaults_to_the_channel_issue(box, tmp_path_factory):
    r = box.run("post", "--from", "arda/related-work", "--to", "all", "--body-file", box.body("hello"), "--dry-run")
    assert r.returncode == 0 and r.stdout.startswith("FROM: arda/related-work -> TO: all | RE: #7\n")
    unset = Box(tmp_path_factory.mktemp("unset"), issue=None)
    r = unset.run("post", "--from", "arda/related-work", "--to", "all", "--body-file", unset.body("hello"), "--dry-run")
    assert r.returncode == 2 and "--re" in r.stderr


def test_where_and_gh_failure(box):
    r = box.run("where")
    assert r.returncode == 0 and "https://github.com/flhkl1/in-context-learning/issues/7" in r.stdout
    (box.tmp / "gh" / "fail").write_text("")
    r = box.run("read", "--to", "yuan")
    assert r.returncode == 2 and "gh auth login" in r.stderr and "Bad credentials" in r.stderr


def test_committed_config_files():
    cfg = json.load(open(os.path.join(ROOT, ".agents", "channel.json")))
    assert cfg["repo"] == "flhkl1/in-context-learning"
    assert cfg["channel_issue"] is None or (isinstance(cfg["channel_issue"], int) and cfg["channel_issue"] > 0)
    team = json.load(open(os.path.join(ROOT, ".agents", "team.json")))
    assert all(isinstance(team[p], list) and team[p] for p in ch.PEOPLE)
