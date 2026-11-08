"""AF3 protein MSA search on a zafdb: Zig MSV prefilter, then jackhmmer on candidates.

Produces the layout of crbn-mg-surf's run_search.py, so assemble.py can read it:

  OUT/<label>/query.fasta
  OUT/<label>/<db>/hits.sto, hits.tbl, command.json, complete.json

Steps:
  1. hmmbuild --singlemx builds each query's model (jackhmmer's iteration-1
     model), named after the label so pass files do not collide.
  2. zafdb msv scores all unique sequences of all databases against all
     queries in one pass.
  3. For each (label, database): zafdb extract writes the candidate records
     in source order; jackhmmer runs with the AF3 flags and -Z set to the
     record count of the original database, using all CPUs.

With --compare ROOT, each output is compared byte for byte with
ROOT/<label>/<db>/hits.sto and the non-comment lines of hits.tbl.

Usage:
  python3 -I tools/af3_search.py --zafdb DB --out OUT \
      --query LABEL=FASTA [--query ...] [--compare ROOT]
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ZAFDB = Path(__file__).resolve().parents[1] / "zig-out/bin/zafdb"
DBS = ["uniprot", "uniref90", "mgnify", "small_bfd"]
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


def read_single_fasta(path):
    lines = Path(path).read_text().splitlines()
    seqs = [line for line in lines[1:] if line and not line.startswith(">")]
    if (
        not lines
        or not lines[0].startswith(">")
        or sum(line.startswith(">") for line in lines) != 1
    ):
        raise ValueError(f"{path}: expected one FASTA record")
    return "".join(seqs).strip()


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def tbl_rows(path):
    return [line for line in path.read_text().splitlines() if not line.startswith("#")]


def search(args, meta, label, db):
    d = args.out / label / db
    d.mkdir(parents=True, exist_ok=True)
    query = args.out / label / "query.fasta"
    cand = d / "candidates.fa"
    t0 = time.time()
    with cand.open("wb") as f:
        subprocess.run(
            [
                str(ZAFDB),
                "--passive-io",
                "extract",
                str(args.zafdb),
                db,
                str(args.out / "msv" / f"{label}.pass"),
            ],
            stdout=f,
            stderr=subprocess.DEVNULL,
            check=True,
        )
    t1 = time.time()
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
        str(meta[db]["records"]),
        "--tblout",
        str(d / "hits.tbl"),
        str(query),
        str(cand),
    ]
    (d / "command.json").write_text(json.dumps(cmd, indent=2) + "\n")
    with (d / "search.log").open("w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
    t2 = time.time()
    n_cand = sum(1 for line in cand.open("rb") if line.startswith(b">"))
    if not args.keep_candidates:
        cand.unlink()
    result = dict(
        command=cmd,
        exit=0,
        candidates=n_cand,
        Z=meta[db]["records"],
        extract_seconds=round(t1 - t0, 1),
        seconds=round(t2 - t1, 1),
        stockholm_bytes=(d / "hits.sto").stat().st_size,
    )
    if args.compare:
        ref = args.compare / label / db
        result["tbl_identical"] = tbl_rows(d / "hits.tbl") == tbl_rows(ref / "hits.tbl")
        result["sto_identical"] = (d / "hits.sto").read_bytes() == (
            ref / "hits.sto"
        ).read_bytes()
    (d / "complete.json").write_text(json.dumps(result, indent=2) + "\n")
    log(
        f"done {label} {db}: candidates={n_cand} jackhmmer={result['seconds']} s"
        + (
            f" identical={result['tbl_identical'] and result['sto_identical']}"
            if args.compare
            else ""
        )
    )
    return dict(
        label=label, db=db, **{k: v for k, v in result.items() if k != "command"}
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zafdb", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--query", action="append", required=True, help="LABEL=FASTA")
    ap.add_argument("--dbs", default=",".join(DBS))
    ap.add_argument("--max-p", default="0.001")
    ap.add_argument("--jobs", type=int, default=2, help="concurrent jackhmmer runs")
    ap.add_argument(
        "--cpu",
        type=int,
        default=0,
        help="jackhmmer threads per run (default: CPUs / jobs)",
    )
    ap.add_argument(
        "--compare", type=Path, help="reference root with <label>/<db>/hits.{sto,tbl}"
    )
    ap.add_argument("--keep-candidates", action="store_true")
    ap.add_argument(
        "--gpu",
        action="store_true",
        help="run the MSV scan on the GPU, one pass per query, overlapping jackhmmer",
    )
    args = ap.parse_args()
    args.out = args.out.resolve()
    if args.cpu == 0:
        args.cpu = max(1, (os.cpu_count() or 2) // args.jobs)
    meta = {
        d["name"]: d
        for d in json.loads((args.zafdb / "meta.json").read_text())["databases"]
    }
    dbs = args.dbs.split(",")
    for db in dbs:
        if db not in meta:
            sys.exit(f"{db} is not in {args.zafdb}")

    t_start = time.time()
    labels = []
    for q in args.query:
        label, fasta = q.split("=", 1)
        seq = read_single_fasta(fasta)
        d = args.out / label
        d.mkdir(parents=True, exist_ok=True)
        (d / "query.fasta").write_text(">query\n" + seq + "\n")
        # hmmbuild --singlemx names the model after the record and ignores -n,
        # so the model is built from a copy named after the label. The name
        # does not change the model; jackhmmer still reads query.fasta.
        (d / "model.fasta").write_text(f">{label}\n" + seq + "\n")
        subprocess.run(
            [
                "hmmbuild",
                "--singlemx",
                "--amino",
                str(d / "query.hmm"),
                str(d / "model.fasta"),
            ],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        labels.append(label)

    mask = sum(meta[db]["bit"] for db in dbs)
    ex = ThreadPoolExecutor(args.jobs)
    futures = []
    msv_seconds = 0.0
    # CPU mode scores all queries in one pass. GPU mode runs one pass per
    # query so that each query's jackhmmer runs (on the CPU) overlap the
    # next query's GPU scan.
    # Longest model first: its jackhmmer runs, usually the heaviest, then
    # overlap the shorter queries' GPU scans.
    lengths = {
        label: len(read_single_fasta(args.out / label / "query.fasta"))
        for label in labels
    }
    by_length = sorted(labels, key=lambda label: -lengths[label])
    passes = [[label] for label in by_length] if args.gpu else [labels]
    for group in passes:
        log(
            f"msv: {', '.join(group)} over {', '.join(dbs)}{' (GPU)' if args.gpu else ''}"
        )
        t0 = time.time()
        with (args.out / "msv.log").open("a") as f:
            subprocess.run(
                [
                    str(ZAFDB),
                    "--passive-io",
                    "msv",
                    "--db",
                    str(args.zafdb),
                    "--out",
                    str(args.out / "msv"),
                    "--max-p",
                    args.max_p,
                    "--dbs",
                    str(mask),
                ]
                + (["--gpu", "--gpu-cpu-threads", "0"] if args.gpu else [])
                + [str(args.out / label / "query.hmm") for label in group],
                stderr=f,
                check=True,
            )
        msv_seconds += time.time() - t0
        log(f"msv: {time.time() - t0:.0f} s")
        futures += [
            ex.submit(search, args, meta, label, db) for label in group for db in dbs
        ]
    results = [f.result() for f in futures]
    ex.shutdown()
    total = time.time() - t_start
    summary = dict(
        msv_seconds=round(msv_seconds, 1),
        total_seconds=round(total, 1),
        gpu=args.gpu,
        jobs=args.jobs,
        cpu_per_job=args.cpu,
        max_p=args.max_p,
        searches=results,
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log(f"all done in {total:.0f} s")
    if args.compare and not all(
        r["tbl_identical"] and r["sto_identical"] for r in results
    ):
        sys.exit("some outputs differ from the reference")


if __name__ == "__main__":
    main()
