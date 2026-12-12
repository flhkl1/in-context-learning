"""Move per-query test results from a Colab runtime to this repository as a short text block.

Colab's runtime disk is not reachable from the laptop, but a notebook cell's printed output is. `pack`
keeps only the fields the analysis needs (id, retriever, k, acc, hit, selected), gzips them and prints
base64 lines between markers. `unpack` reads that text and writes one gzipped per_query.jsonl per
results folder, as the other archives in experiments/ are stored.

  python paper/compact_results.py pack RUN_DIR > packed.txt            # on Colab
  python paper/compact_results.py unpack packed.txt OUT_DIR             # here
"""
import base64
import gzip
import io
import json
import sys
from pathlib import Path

KEEP = ("id", "retriever", "k", "acc", "hit", "selected")
BEGIN, END = "-----BEGIN RESULTS-----", "-----END RESULTS-----"


def pack(run: Path) -> str:
    rows = []
    for f in sorted(run.rglob("results_*/per_query.jsonl")):
        folder = str(f.parent.relative_to(run))
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows.append([folder] + [r.get(k) for k in KEEP])
    blob = base64.b64encode(gzip.compress(json.dumps(rows, separators=(",", ":")).encode(), 9)).decode()
    body = "\n".join(blob[i:i + 100] for i in range(0, len(blob), 100))
    return f"{BEGIN}\n{body}\n{END}"


def unpack(text: str, out: Path) -> dict:
    body = text.split(BEGIN, 1)[1].split(END, 1)[0]
    rows = json.loads(gzip.decompress(base64.b64decode("".join(body.split()))))
    by_folder = {}
    for folder, *vals in rows:
        by_folder.setdefault(folder, []).append(dict(zip(KEEP, vals)))
    for folder, recs in by_folder.items():
        d = out / folder
        d.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as g:
            g.write("".join(json.dumps(r) + "\n" for r in recs).encode())
        (d / "per_query.jsonl.gz").write_bytes(buf.getvalue())
    return {k: len(v) for k, v in by_folder.items()}


if __name__ == "__main__":
    if sys.argv[1] == "pack":
        print(pack(Path(sys.argv[2])))
    else:
        print(unpack(Path(sys.argv[2]).read_text(), Path(sys.argv[3])))
