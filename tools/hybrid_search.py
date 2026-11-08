"""Run AF3's jackhmmer on zafdb MSV candidates and compare with a full search.

For every query and database: extract the records whose sequence passed
`zafdb msv`, run jackhmmer with the AF3 reference flags plus `-Z` set to the
record count of the original database, and compare hits.tbl (non-comment
lines) and hits.sto byte for byte with a reference run over the full FASTA.

Usage:
  python3 -I tools/hybrid_search.py --zafdb DB --msv MSVDIR --out OUT \
      --query NAME=QUERY_FASTA=REFERENCE_DIR [...] [--dbs uniref90,...]

REFERENCE_DIR holds <db>/hits.tbl and <db>/hits.sto from the full search.
The query FASTA must be the one used for the reference (its name appears in
the outputs). NAME must match the MSV pass file NAME.pass.
"""

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ZAFDB = Path(__file__).resolve().parents[1] / "zig-out/bin/zafdb"
AF3_FLAGS = [
    "--noali",
    "--F1",
    "0.0005",
    "--F2",
    "0.00005",
    "--F3",
    "0.0000005",
    "-N",
    "1",
    "-E",
    "0.0001",
    "--incE",
    "0.0001",
]


def tbl_rows(path):
    return [line for line in path.read_text().splitlines() if not line.startswith("#")]


def run_one(args, meta, name, query, ref, db):
    d = args.out / name / db
    d.mkdir(parents=True, exist_ok=True)
    cand = d / "candidates.fa"
    t0 = time.time()
    with cand.open("wb") as f:
        subprocess.run(
            [
                str(ZAFDB),
                "extract",
                str(args.zafdb),
                db,
                str(args.msv / f"{name}.pass"),
            ],
            stdout=f,
            stderr=subprocess.DEVNULL,
            check=True,
        )
    t1 = time.time()
    z = meta[db]["records"]
    cmd = [
        "jackhmmer",
        "-o",
        "/dev/null",
        "-A",
        str(d / "hits.sto"),
        *AF3_FLAGS,
        "--cpu",
        str(args.cpu),
        "-Z",
        str(z),
        "--tblout",
        str(d / "hits.tbl"),
        str(query),
        str(cand),
    ]
    subprocess.run(cmd, check=True)
    t2 = time.time()
    n_cand = sum(1 for line in cand.open("rb") if line.startswith(b">"))
    ours, theirs = tbl_rows(d / "hits.tbl"), tbl_rows(ref / db / "hits.tbl")
    sto_same = (d / "hits.sto").read_bytes() == (ref / db / "hits.sto").read_bytes()
    reference = (
        json.loads((ref / db / "complete.json").read_text())
        if (ref / db / "complete.json").exists()
        else {}
    )
    return dict(
        query=name,
        db=db,
        candidates=n_cand,
        Z=z,
        extract_s=round(t1 - t0, 1),
        jackhmmer_s=round(t2 - t1, 1),
        hits=len(ours),
        reference_hits=len(theirs),
        tbl_identical=ours == theirs,
        sto_identical=sto_same,
        reference_jackhmmer_s=round(reference.get("seconds", 0), 1),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zafdb", type=Path, required=True)
    ap.add_argument("--msv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--query", action="append", required=True)
    ap.add_argument("--dbs", default="uniref90,small_bfd,mgnify,uniprot")
    ap.add_argument("--cpu", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    meta = {
        d["name"]: d
        for d in json.loads((args.zafdb / "meta.json").read_text())["databases"]
    }
    jobs = []
    for q in args.query:
        name, query, ref = q.split("=", 2)
        for db in args.dbs.split(","):
            jobs.append((name, Path(query), Path(ref), db))
    with ThreadPoolExecutor(args.jobs) as ex:
        results = list(ex.map(lambda j: run_one(args, meta, *j), jobs))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    for r in results:
        print(json.dumps(r))
    if not all(r["tbl_identical"] and r["sto_identical"] for r in results):
        sys.exit("some outputs differ from the reference")


if __name__ == "__main__":
    main()
