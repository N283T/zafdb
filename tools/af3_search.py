"""AlphaFold 3 protein and RNA MSA (and template) sequence search on a zafdb store.

For protein stores, runs the zafdb 8-bit MSV prefilter across merged protein
databases, then runs jackhmmer on the passing candidates with `-Z` set to each
original database's record count. Optionally converts Stockholm alignments to
AF3-style A3M files (`unpaired.a3m`, `paired.a3m`) and runs AF3's `hmmbuild` +
`hmmsearch` template search against `pdb_seqres`.

For RNA stores, runs the zafdb 8-bit dual-strand SSV prefilter, then runs
`nhmmer --rna` on the passing candidates with `-Z` set to each original
database's single-strand size in Megabases (`residues / 1e6`). Optionally aligns
hits to the query profile with `hmmbuild` + `hmmalign` and merges
`unpaired.a3m` in AF3 order (`rfam`, `rnacentral`, `nt_rna`).

Output layout:

  OUT/
    summary.json
    msv.log
    msv/<label>.pass, msv.json
    <label>/
      query.fasta
      model.fasta
      query.hmm
      <db>/hits.sto, hits.tbl, command.json, complete.json, search.log
      unpaired.a3m          (unless --no-a3m)
      paired.a3m            (protein only, unless --no-a3m; from uniprot if searched)
      pdb_seqres/           (protein only, when --pdb-seqres is given)
        uniref90.afa, profile.hmm, hits.sto, hits.tbl, hits.a3m,
        command.json, complete.json, search.log

With `--compare ROOT`, each `<label>/<db>/hits.sto` and the non-comment rows of
`<label>/<db>/hits.tbl` are checked for byte-for-byte identity against
`ROOT/<label>/<db>/`.

Usage:
  python3 -I tools/af3_search.py --zafdb DB --out OUT \\
      --query LABEL=FASTA [--query FASTA ...] [--fasta MULTI.fa ...] \\
      [--pdb-seqres ~/pdb/af3/v3.0/pdb_seqres_2022_09_28.fasta] \\
      [--gpu] [--compare ROOT]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, TextIO

DEFAULT_ZAFDB_BIN = Path(__file__).resolve().parents[1] / "zig-out/bin/zafdb"
DBS = ["uniprot", "uniref90", "mgnify", "small_bfd"]
RNA_DBS = ["rfam", "rnacentral", "nt_rna"]
RNA_ALPHABET = "ACGU-RYMKSWHBVDN*~"
RNA_SHORT_SEQUENCE_CUTOFF = 50

AF3_JACKHMMER_FLAGS = [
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

# AF3 DataPipeline default hmmsearch settings for pdb_seqres template search.
AF3_HMMSEARCH_FLAGS = [
    "--noali",
    "--F1",
    "0.1",
    "--F2",
    "0.1",
    "--F3",
    "0.1",
    "-E",
    "100",
    "--incE",
    "100",
    "--domE",
    "100",
    "--incdomE",
    "100",
]

# AF3 DataPipeline per-database sequence limits and merge orders.
AF3_MAX_SEQUENCES: dict[str, int] = {
    "uniref90": 10_000,
    "small_bfd": 5_000,
    "mgnify": 5_000,
    "uniprot": 50_000,
    "rfam": 10_000,
    "rnacentral": 10_000,
    "nt_rna": 10_000,
}
UNPAIRED_MERGE_ORDER = ("uniref90", "small_bfd", "mgnify")
RNA_MERGE_ORDER = ("rfam", "rnacentral", "nt_rna")

_LOWER_RE = re.compile(r"[a-z]+")
_LABEL_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def resolve_zafdb_bin(explicit: Path | None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"zafdb binary not found: {explicit}")
        return explicit
    if DEFAULT_ZAFDB_BIN.is_file():
        return DEFAULT_ZAFDB_BIN
    found = shutil.which("zafdb")
    if found:
        return Path(found)
    raise FileNotFoundError(
        f"zafdb binary not found at {DEFAULT_ZAFDB_BIN} or in PATH; "
        "build with `zig build -Doptimize=ReleaseFast` or pass --zafdb-bin"
    )


def read_fasta_records(path: Path) -> list[tuple[str, str]]:
    """Read one or more FASTA records as (header, sequence) pairs."""
    records: list[tuple[str, str]] = []
    header: str | None = None
    chunks: list[str] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(chunks)))
            header = line[1:].strip()
            chunks = []
        else:
            if header is None:
                raise ValueError(f"{path}: sequence line before FASTA header")
            chunks.append(line)
    if header is not None:
        records.append((header, "".join(chunks)))
    if not records:
        raise ValueError(f"{path}: no FASTA records found")
    return records


def read_single_fasta(path: Path) -> str:
    records = read_fasta_records(path)
    if len(records) != 1:
        raise ValueError(f"{path}: expected one FASTA record, got {len(records)}")
    seq = records[0][1]
    if not seq:
        raise ValueError(f"{path}: empty sequence")
    return seq


def sanitize_label(raw: str) -> str:
    token = raw.split(None, 1)[0] if raw else ""
    label = re.sub(r"[^A-Za-z0-9._-]+", "_", token).strip("_")
    if not label or not _LABEL_RE.match(label):
        raise ValueError(f"invalid query label: {raw!r}")
    return label


def parse_queries(
    query_specs: Iterable[str], fasta_paths: Iterable[Path]
) -> list[tuple[str, str]]:
    """Return ordered (label, sequence) pairs from --query and --fasta options."""
    queries: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(label: str, seq: str) -> None:
        if not _LABEL_RE.match(label):
            raise ValueError(f"invalid query label {label!r} (use [A-Za-z0-9._-]+)")
        if label in seen:
            raise ValueError(f"duplicate query label: {label}")
        if not seq:
            raise ValueError(f"query {label!r} has an empty sequence")
        seen.add(label)
        queries.append((label, seq))

    for spec in query_specs:
        if "=" in spec:
            label, fasta_str = spec.split("=", 1)
            add(label, read_single_fasta(Path(fasta_str)))
        else:
            p = Path(spec)
            add(sanitize_label(p.stem), read_single_fasta(p))

    for fasta_path in fasta_paths:
        for header, seq in read_fasta_records(fasta_path):
            add(sanitize_label(header), seq)

    if not queries:
        raise ValueError("at least one --query or --fasta is required")
    return queries


def align_sequence_to_gapless_query(sequence: str, query_sequence: str) -> str:
    """Project an aligned sequence onto a gapless query (A3M rules)."""
    if len(sequence) != len(query_sequence):
        raise ValueError(
            f"aligned length mismatch: {len(sequence)} != {len(query_sequence)}"
        )
    out: list[str] = []
    for q_ch, s_ch in zip(query_sequence, sequence):
        if q_ch in ("-", "."):
            if s_ch not in ("-", "."):
                out.append(s_ch.lower())
        else:
            out.append("-" if s_ch == "." else s_ch)
    return "".join(out)


def convert_stockholm_to_a3m(
    stockholm: TextIO,
    *,
    max_sequences: int | None = None,
    remove_first_row_gaps: bool = True,
    linewidth: int | None = None,
) -> str:
    """Convert a HMMER Stockholm alignment to A3M, matching AF3's parsers.py."""
    if linewidth is not None and linewidth <= 0:
        raise ValueError("linewidth must be > 0 or None")

    sequences: dict[str, list[str]] = {}
    descriptions: dict[str, str] = {}
    reached_max = False

    for raw in stockholm:
        reached_max = bool(max_sequences and len(sequences) >= max_sequences)
        line = raw.strip()
        if not line or line.startswith(("#", "//")):
            continue
        seqname, aligned_seq = line.split(maxsplit=1)
        if seqname not in sequences:
            if reached_max:
                continue
            sequences[seqname] = []
        sequences[seqname].append(aligned_seq)

    if not sequences:
        return ""

    stockholm.seek(0)
    for raw in stockholm:
        line = raw.strip()
        if line[:4] == "#=GS":
            columns = line.split(maxsplit=3)
            if len(columns) < 3:
                continue
            seqname, feature = columns[1], columns[2]
            value = columns[3] if len(columns) == 4 else ""
            if feature != "DE":
                continue
            if reached_max and seqname not in sequences:
                continue
            descriptions[seqname] = value
            if len(descriptions) == len(sequences):
                break

    joined = {name: "".join(parts) for name, parts in sequences.items()}
    query_seq = next(iter(joined.values()))

    chunks: list[str] = []
    for seqname, sto_seq in joined.items():
        if remove_first_row_gaps:
            seq = align_sequence_to_gapless_query(sto_seq, query_seq).replace(".", "")
        else:
            seq = sto_seq.replace(".", "")
        chunks.append(f">{seqname} {descriptions.get(seqname, '')}")
        if linewidth:
            chunks.extend(
                seq[i : i + linewidth] for i in range(0, len(seq), linewidth)
            )
        else:
            chunks.append(seq)
    return "\n".join(chunks) + "\n"


def parse_a3m_records(a3m: str) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    desc: str | None = None
    parts: list[str] = []
    for line in a3m.splitlines():
        if line.startswith(">"):
            if desc is not None:
                records.append((desc, "".join(parts)))
            desc = line[1:]
            parts = []
        elif line:
            parts.append(line.strip())
    if desc is not None:
        records.append((desc, "".join(parts)))
    return records


def stockholm_file_to_a3m(
    sto_path: Path,
    query_seq: str,
    *,
    max_sequences: int | None = None,
    remove_first_row_gaps: bool = True,
    linewidth: int | None = None,
) -> str:
    with sto_path.open("r") as f:
        a3m = convert_stockholm_to_a3m(
            f,
            max_sequences=max_sequences,
            remove_first_row_gaps=remove_first_row_gaps,
            linewidth=linewidth,
        )
    if not a3m:
        return f">query\n{query_seq}\n"
    return a3m


def merge_a3ms(query_seq: str, a3ms: Iterable[str], *, deduplicate: bool = True) -> str:
    """Merge A3M strings in order, deduplicating by deletion-only sequences (AF3)."""
    out: list[str] = [f">query\n{query_seq}"]
    seen: set[str] = {query_seq}
    for a3m in a3ms:
        for desc, seq in parse_a3m_records(a3m):
            key = _LOWER_RE.sub("", seq)
            if deduplicate and key in seen:
                continue
            seen.add(key)
            out.append(f">{desc}\n{seq}")
    return "\n".join(out) + "\n"


def a3m_to_afa(a3m: str) -> str:
    """Strip lowercase insertions from A3M to produce aligned FASTA for hmmbuild."""
    lines: list[str] = []
    for desc, seq in parse_a3m_records(a3m):
        lines.append(f">{desc}\n{_LOWER_RE.sub('', seq)}\n")
    return "".join(lines)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def tbl_rows(path: Path) -> list[str]:
    return [line for line in path.read_text().splitlines() if not line.startswith("#")]


def search_db(
    args: argparse.Namespace,
    zafdb_bin: Path,
    meta: dict[str, dict],
    label: str,
    db: str,
) -> dict:
    d = args.out / label / db
    d.mkdir(parents=True, exist_ok=True)
    query = args.out / label / "query.fasta"
    cand = d / "candidates.fa"
    t0 = time.time()
    with cand.open("wb") as f:
        subprocess.run(
            [
                str(zafdb_bin),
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
    with cand.open("rb") as f:
        n_cand = sum(1 for line in f if line.startswith(b">"))
    z_value = str(meta[db]["records"])
    cmd = [
        "jackhmmer",
        "-o",
        "/dev/null",
        "-A",
        str(d / "hits.sto"),
        *AF3_JACKHMMER_FLAGS,
        "--cpu",
        str(args.cpu),
        "-Z",
        z_value,
    ]
    if args.dom_z:
        cmd.extend(["--domZ", z_value])
    cmd.extend(
        [
            "--tblout",
            str(d / "hits.tbl"),
            str(query),
            str(cand),
        ]
    )
    (d / "command.json").write_text(json.dumps(cmd, indent=2) + "\n")
    if n_cand == 0:
        (d / "hits.sto").write_bytes(b"")
        (d / "hits.tbl").write_text("")
        (d / "search.log").write_text("0 candidates extracted; skipped jackhmmer\n")
    else:
        with (d / "search.log").open("w") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
    t2 = time.time()
    if not args.keep_candidates:
        cand.unlink()
    result: dict = dict(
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


def search_templates(
    args: argparse.Namespace, label: str, query_seq: str, pdb_seqres: Path
) -> dict:
    """Run AF3 template search: hmmbuild on uniref90 MSA -> hmmsearch on pdb_seqres."""
    uniref_sto = args.out / label / "uniref90" / "hits.sto"
    d = args.out / label / "pdb_seqres"
    d.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    uniref_a3m = stockholm_file_to_a3m(
        uniref_sto, query_seq, max_sequences=AF3_MAX_SEQUENCES["uniref90"]
    )
    afa_path = d / "uniref90.afa"
    afa_path.write_text(a3m_to_afa(uniref_a3m))
    profile_path = d / "profile.hmm"

    build_cmd = [
        "hmmbuild",
        "--informat",
        "afa",
        "--amino",
        str(profile_path),
        str(afa_path),
    ]
    subprocess.run(build_cmd, stdout=subprocess.DEVNULL, check=True)

    sto_path = d / "hits.sto"
    tbl_path = d / "hits.tbl"
    search_cmd = [
        "hmmsearch",
        "-o",
        "/dev/null",
        "--cpu",
        str(args.cpu),
        *AF3_HMMSEARCH_FLAGS,
        "--tblout",
        str(tbl_path),
        "-A",
        str(sto_path),
        str(profile_path),
        str(pdb_seqres),
    ]
    (d / "command.json").write_text(
        json.dumps({"hmmbuild": build_cmd, "hmmsearch": search_cmd}, indent=2) + "\n"
    )
    with (d / "search.log").open("w") as f:
        subprocess.run(search_cmd, stdout=f, stderr=subprocess.STDOUT, check=True)

    with sto_path.open("r") as f:
        hits_a3m = convert_stockholm_to_a3m(
            f, remove_first_row_gaps=False, linewidth=60
        )
    (d / "hits.a3m").write_text(hits_a3m)
    t1 = time.time()

    n_hits = len(tbl_rows(tbl_path))
    result = dict(
        label=label,
        db="pdb_seqres",
        exit=0,
        hits=n_hits,
        seconds=round(t1 - t0, 1),
        stockholm_bytes=sto_path.stat().st_size,
        a3m_bytes=(d / "hits.a3m").stat().st_size,
    )
    (d / "complete.json").write_text(json.dumps(result, indent=2) + "\n")
    log(f"done {label} pdb_seqres: hits={n_hits} hmmsearch={result['seconds']} s")
    return result


def assemble_a3ms(out_dir: Path, label: str, query_seq: str, dbs: list[str]) -> dict:
    """Write AF3 unpaired.a3m and paired.a3m for one query from per-DB hits.sto."""
    d = out_dir / label
    per_db: dict[str, str] = {}
    for db in dbs:
        per_db[db] = stockholm_file_to_a3m(
            d / db / "hits.sto",
            query_seq,
            max_sequences=AF3_MAX_SEQUENCES.get(db),
        )

    info: dict[str, int] = {}
    unpaired_sources = [per_db[db] for db in UNPAIRED_MERGE_ORDER if db in per_db]
    if unpaired_sources:
        unpaired = merge_a3ms(query_seq, unpaired_sources, deduplicate=True)
        (d / "unpaired.a3m").write_text(unpaired)
        info["unpaired_sequences"] = len(parse_a3m_records(unpaired))
    if "uniprot" in per_db:
        paired = merge_a3ms(query_seq, [per_db["uniprot"]], deduplicate=True)
        (d / "paired.a3m").write_text(paired)
        info["paired_sequences"] = len(parse_a3m_records(paired))
    return info


def search_db_rna(
    args: argparse.Namespace,
    zafdb_bin: Path,
    meta: dict[str, dict],
    label: str,
    db: str,
    query_seq: str,
) -> dict:
    d = args.out / label / db
    d.mkdir(parents=True, exist_ok=True)
    query = args.out / label / "query.fasta"
    cand = d / "candidates.fa"
    t0 = time.time()
    with cand.open("wb") as f:
        subprocess.run(
            [
                str(zafdb_bin),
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
    with cand.open("rb") as f:
        n_cand = sum(1 for line in f if line.startswith(b">"))
    z_value = f"{meta[db]['residues'] / 1e6:.6f}"
    f3 = "0.02" if len(query_seq) < RNA_SHORT_SEQUENCE_CUTOFF else "0.00001"
    cmd = [
        "nhmmer",
        "-o",
        "/dev/null",
        "--noali",
        "--cpu",
        str(args.cpu),
        "-E",
        "0.001",
        "--rna",
        "-A",
        str(d / "hits.sto"),
        "--F3",
        f3,
        "-Z",
        z_value,
    ]
    if args.strand == "watson":
        cmd.append("--watson")
    elif args.strand == "crick":
        cmd.append("--crick")
    cmd.extend(
        [
            "--tblout",
            str(d / "hits.tbl"),
            str(query),
            str(cand),
        ]
    )
    (d / "command.json").write_text(json.dumps(cmd, indent=2) + "\n")
    if n_cand == 0:
        (d / "hits.sto").write_bytes(b"")
        (d / "hits.tbl").write_text("")
        (d / "search.log").write_text("0 candidates extracted; skipped nhmmer\n")
    else:
        with (d / "search.log").open("w") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
    t2 = time.time()
    if not args.keep_candidates:
        cand.unlink()
    result: dict = dict(
        command=cmd,
        exit=0,
        candidates=n_cand,
        Z=float(z_value),
        f3=f3,
        strand=args.strand,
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
        f"done {label} {db}: candidates={n_cand} nhmmer={result['seconds']} s"
        + (
            f" identical={result['tbl_identical'] and result['sto_identical']}"
            if args.compare
            else ""
        )
    )
    return dict(
        label=label, db=db, **{k: v for k, v in result.items() if k != "command"}
    )


def assemble_rna_a3ms(out_dir: Path, label: str, query_seq: str, dbs: list[str]) -> dict:
    """Align nhmmer hits to the query RNA profile and merge AF3 unpaired.a3m."""
    d = out_dir / label
    query_fasta = d / "query.fasta"
    align_profile = d / "align_profile.hmm"
    subprocess.run(
        [
            "hmmbuild",
            "--informat",
            "afa",
            "--rna",
            str(align_profile),
            str(query_fasta),
        ],
        stdout=subprocess.DEVNULL,
        check=True,
    )

    per_db: dict[str, str] = {}
    for db in dbs:
        sto_path = d / db / "hits.sto"
        if sto_path.stat().st_size == 0:
            per_db[db] = ""
            continue
        max_hits = max(1, AF3_MAX_SEQUENCES.get(db, 10_000) - 1)
        with sto_path.open("r") as f:
            raw_a3m = convert_stockholm_to_a3m(
                f, max_sequences=max_hits, remove_first_row_gaps=False
            )
        if not raw_a3m:
            per_db[db] = ""
            continue
        hits_in = d / db / "hits_raw.fa"
        hits_out = d / db / "hits_aligned.a2m"
        # hmmalign expects unaligned (gapless) sequences.
        ungapped = "".join(
            f">{desc}\n{seq.replace('-', '').replace('.', '')}\n"
            for desc, seq in parse_a3m_records(raw_a3m)
        )
        hits_in.write_text(ungapped)
        subprocess.run(
            [
                "hmmalign",
                "-o",
                str(hits_out),
                "--outformat",
                "A2M",
                str(align_profile),
                str(hits_in),
            ],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        per_db[db] = hits_out.read_text()
        hits_in.unlink()

    ordered = [per_db[db] for db in RNA_MERGE_ORDER if db in per_db and per_db[db]]
    for db in dbs:
        if db not in RNA_MERGE_ORDER and per_db.get(db):
            ordered.append(per_db[db])
    unpaired = merge_a3ms(query_seq, ordered, deduplicate=True)
    (d / "unpaired.a3m").write_text(unpaired)
    return {"unpaired_sequences": len(parse_a3m_records(unpaired))}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Run AF3 protein or RNA MSA (and optional pdb_seqres template) search on zafdb."
    )
    ap.add_argument("--zafdb", type=Path, required=True, help="zafdb store directory")
    ap.add_argument(
        "--zafdb-bin",
        type=Path,
        default=None,
        help=f"path to zafdb binary (default: {DEFAULT_ZAFDB_BIN} or PATH)",
    )
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument(
        "--query",
        action="append",
        default=[],
        help="single-record FASTA as LABEL=FASTA or FASTA (repeatable)",
    )
    ap.add_argument(
        "--fasta",
        type=Path,
        action="append",
        default=[],
        help="FASTA file with one or more queries; record IDs become labels (repeatable)",
    )
    ap.add_argument(
        "--dbs",
        default=None,
        help="comma-separated zafdb databases to search (default: all standard DBs for the store alphabet)",
    )
    ap.add_argument(
        "--pdb-seqres",
        type=Path,
        default=None,
        help="pdb_seqres FASTA for AF3 protein template hmmsearch (requires uniref90 in --dbs)",
    )
    ap.add_argument(
        "--no-a3m",
        action="store_true",
        help="skip writing unpaired.a3m (and paired.a3m for protein)",
    )
    ap.add_argument(
        "--max-p",
        default=None,
        help="MSV/SSV P-value cutoff for zafdb prefilter (default: 0.001 protein, 0.025 RNA)",
    )
    ap.add_argument(
        "--vit-p",
        default=None,
        help="RNA Stage 2 Viterbi P-value cutoff (default: 0.006; 0 disables Stage 2)",
    )
    ap.add_argument(
        "--strand",
        choices=("both", "watson", "crick"),
        default="both",
        help="strand to search for RNA stores (default: both)",
    )
    ap.add_argument(
        "--dom-z",
        action="store_true",
        help="also pass --domZ equal to -Z to jackhmmer (AF3 sharded mode; differs from unsharded jackhmmer tblout)",
    )
    ap.add_argument("--jobs", type=int, default=2, help="concurrent jackhmmer/nhmmer runs")
    ap.add_argument(
        "--cpu",
        type=int,
        default=0,
        help="threads per jackhmmer/nhmmer/hmmsearch run (default: CPUs / jobs)",
    )
    ap.add_argument(
        "--compare",
        type=Path,
        help="reference root with <label>/<db>/hits.{sto,tbl} for byte comparison",
    )
    ap.add_argument("--keep-candidates", action="store_true")
    ap.add_argument(
        "--gpu",
        action="store_true",
        help="run the MSV scan on the Metal GPU, one pass per query, overlapping jackhmmer",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.out = args.out.resolve()
    if args.cpu == 0:
        args.cpu = max(1, (os.cpu_count() or 2) // args.jobs)

    try:
        zafdb_bin = resolve_zafdb_bin(args.zafdb_bin)
        queries = parse_queries(args.query, args.fasta)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"error: {e}")

    store_meta = json.loads((args.zafdb / "meta.json").read_text())
    is_rna = store_meta.get("alphabet") == RNA_ALPHABET
    alphabet_flag = "--rna" if is_rna else "--amino"
    meta = {d["name"]: d for d in store_meta["databases"]}
    if args.dbs is None:
        default_dbs = RNA_DBS if is_rna else DBS
        dbs = [db for db in default_dbs if db in meta]
        if not dbs:
            dbs = list(meta.keys())
    else:
        dbs = [db for db in args.dbs.split(",") if db]
    for db in dbs:
        if db not in meta:
            sys.exit(f"error: {db} is not in {args.zafdb}")
    if args.max_p is None:
        args.max_p = "0.025" if is_rna else "0.001"
    if args.vit_p is None and is_rna:
        args.vit_p = "0.006"
    if args.pdb_seqres is not None:
        if is_rna:
            sys.exit("error: --pdb-seqres is only supported for protein stores")
        if not args.pdb_seqres.is_file():
            sys.exit(f"error: --pdb-seqres not found: {args.pdb_seqres}")
        if "uniref90" not in dbs:
            sys.exit("error: --pdb-seqres requires uniref90 in --dbs")

    t_start = time.time()
    seqs_by_label: dict[str, str] = {}
    for label, seq in queries:
        seqs_by_label[label] = seq
        d = args.out / label
        d.mkdir(parents=True, exist_ok=True)
        (d / "query.fasta").write_text(">query\n" + seq + "\n")
        # hmmbuild --singlemx names the model after the record and ignores -n,
        # so the model is built from a copy named after the label. The name
        # does not change the model; jackhmmer/nhmmer still reads query.fasta.
        (d / "model.fasta").write_text(f">{label}\n" + seq + "\n")
        subprocess.run(
            [
                "hmmbuild",
                "--singlemx",
                alphabet_flag,
                str(d / "query.hmm"),
                str(d / "model.fasta"),
            ],
            stdout=subprocess.DEVNULL,
            check=True,
        )

    labels = [label for label, _ in queries]
    mask = sum(meta[db]["bit"] for db in dbs)
    msv_seconds = 0.0

    # CPU mode scores all queries in one pass. GPU mode runs one pass per
    # query (longest first) so each query's CPU searches overlap the next
    # query's GPU scan.
    by_length = sorted(labels, key=lambda label: -len(seqs_by_label[label]))
    passes = [[label] for label in by_length] if args.gpu else [labels]

    with ThreadPoolExecutor(args.jobs) as ex:
        futures = []
        for pass_idx, group in enumerate(passes):
            mode_note = ""
            if args.gpu:
                mode_note = " (GPU hybrid)" if pass_idx == 0 else " (GPU)"
            log(f"msv: {', '.join(group)} over {', '.join(dbs)}{mode_note}")
            t0 = time.time()
            msv_cmd = [
                str(zafdb_bin),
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
            if is_rna and args.vit_p is not None:
                msv_cmd.extend(["--vit-p", args.vit_p])
            if is_rna and args.strand != "both":
                msv_cmd.extend(["--strand", args.strand])
            if args.gpu:
                msv_cmd.append("--gpu")
                if pass_idx > 0:
                    msv_cmd.extend(["--gpu-cpu-threads", "0"])
            msv_cmd.extend(str(args.out / label / "query.hmm") for label in group)
            with (args.out / "msv.log").open("a") as f:
                subprocess.run(msv_cmd, stderr=f, check=True)
            elapsed = time.time() - t0
            msv_seconds += elapsed
            log(f"msv: {elapsed:.0f} s")
            if is_rna:
                futures += [
                    ex.submit(
                        search_db_rna,
                        args,
                        zafdb_bin,
                        meta,
                        label,
                        db,
                        seqs_by_label[label],
                    )
                    for label in group
                    for db in dbs
                ]
            else:
                futures += [
                    ex.submit(search_db, args, zafdb_bin, meta, label, db)
                    for label in group
                    for db in dbs
                ]
        results = [f.result() for f in futures]

        template_results: list[dict] = []
        if args.pdb_seqres is not None:
            tmpl_futures = [
                ex.submit(
                    search_templates,
                    args,
                    label,
                    seqs_by_label[label],
                    args.pdb_seqres,
                )
                for label in by_length
            ]
            template_results = [f.result() for f in tmpl_futures]

    a3m_summary: dict[str, dict] = {}
    if not args.no_a3m:
        for label in labels:
            if is_rna:
                a3m_summary[label] = assemble_rna_a3ms(
                    args.out, label, seqs_by_label[label], dbs
                )
            else:
                a3m_summary[label] = assemble_a3ms(
                    args.out, label, seqs_by_label[label], dbs
                )

    total = time.time() - t_start
    summary: dict = dict(
        alphabet="rna" if is_rna else "amino",
        msv_seconds=round(msv_seconds, 1),
        total_seconds=round(total, 1),
        gpu=args.gpu,
        jobs=args.jobs,
        cpu_per_job=args.cpu,
        max_p=args.max_p,
        dom_z=args.dom_z,
        searches=results,
    )
    if is_rna:
        summary["strand"] = args.strand
        summary["vit_p"] = args.vit_p
    if template_results:
        summary["templates"] = template_results
    if a3m_summary:
        summary["a3m"] = a3m_summary
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log(f"all done in {total:.0f} s")
    if args.compare and not all(
        r["tbl_identical"] and r["sto_identical"] for r in results
    ):
        sys.exit("some outputs differ from the reference")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
