"""Populate AlphaFold 3 input JSON files with protein and RNA MSAs via zafdb.

Reads an AF3 input JSON (`dialect: "alphafold3"`), deduplicates unique protein
and RNA chain sequences (handling homomers where `id` is a list), runs
`af3_search.main()` against the supplied protein and/or RNA zafdb stores, and
writes a new AF3 JSON with `unpairedMsa` / `pairedMsa` (or `*Path` equivalents
with `--use-paths`, automatically bumping `version` to at least 2).

All other sequence entries (DNA, ligands, modifications, bondedAtomPairs, etc.)
are preserved verbatim.

Usage:
  python3 -I tools/af3_json.py \\
      --input input.json --output input_msa.json --work-dir out_msa \\
      --protein-zafdb ~/pdb/af3/v3.0/zafdb \\
      --rna-zafdb ~/pdb/af3/v3.0/zafdb-rna \\
      [--pdb-seqres ~/pdb/af3/v3.0/pdb_seqres_2022_09_28.fasta] \\
      [--gpu] [--jobs 2] [--cpu 0] [--use-paths] [--overwrite]
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import af3_search


def _has_msa(entry: dict[str, Any], inline_key: str, path_key: str) -> bool:
    return inline_key in entry or path_key in entry


def _chain_label(entry: dict[str, Any]) -> str:
    raw = entry.get("id", "chain")
    if isinstance(raw, list):
        return str(raw[0]) if raw else "chain"
    return str(raw)


def _needs_protein_msa(entry: dict[str, Any], overwrite: bool) -> bool:
    if overwrite:
        return True
    return not _has_msa(entry, "unpairedMsa", "unpairedMsaPath") or not _has_msa(
        entry, "pairedMsa", "pairedMsaPath"
    )


def _needs_rna_msa(entry: dict[str, Any], overwrite: bool) -> bool:
    if overwrite:
        return True
    return not _has_msa(entry, "unpairedMsa", "unpairedMsaPath")


def _write_fasta(path: Path, records: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f">{label}\n{seq}\n" for label, seq in records))


def _set_msa_field(
    entry: dict[str, Any],
    inline_key: str,
    path_key: str,
    a3m_path: Path,
    *,
    use_paths: bool,
    overwrite: bool,
) -> None:
    if not overwrite and _has_msa(entry, inline_key, path_key):
        return
    entry.pop(inline_key, None)
    entry.pop(path_key, None)
    if use_paths:
        entry[path_key] = str(a3m_path.resolve())
    else:
        entry[inline_key] = a3m_path.read_text()


def _run_search(
    *,
    zafdb: Path,
    out_dir: Path,
    fasta_path: Path,
    zafdb_bin: Path | None,
    pdb_seqres: Path | None,
    gpu: bool,
    jobs: int,
    cpu: int,
) -> None:
    argv = [
        "--zafdb",
        str(zafdb),
        "--out",
        str(out_dir),
        "--fasta",
        str(fasta_path),
        "--jobs",
        str(jobs),
        "--cpu",
        str(cpu),
    ]
    if zafdb_bin is not None:
        argv.extend(["--zafdb-bin", str(zafdb_bin)])
    if pdb_seqres is not None:
        argv.extend(["--pdb-seqres", str(pdb_seqres)])
    if gpu:
        argv.append("--gpu")
    rc = af3_search.main(argv)
    if rc != 0:
        raise RuntimeError(f"af3_search failed with exit code {rc}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Populate an AlphaFold 3 input JSON with protein/RNA MSAs using zafdb."
    )
    ap.add_argument("--input", type=Path, required=True, help="input AF3 JSON file")
    ap.add_argument("--output", type=Path, required=True, help="output AF3 JSON file")
    ap.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="directory for intermediate search outputs and A3M files",
    )
    ap.add_argument(
        "--protein-zafdb",
        type=Path,
        default=None,
        help="protein zafdb store directory",
    )
    ap.add_argument(
        "--rna-zafdb",
        type=Path,
        default=None,
        help="RNA zafdb store directory",
    )
    ap.add_argument(
        "--pdb-seqres",
        type=Path,
        default=None,
        help="optional pdb_seqres FASTA forwarded to protein template hmmsearch",
    )
    ap.add_argument(
        "--zafdb-bin",
        type=Path,
        default=None,
        help="path to zafdb binary",
    )
    ap.add_argument(
        "--gpu",
        action="store_true",
        help="use Metal GPU acceleration in zafdb MSV/SSV scans",
    )
    ap.add_argument(
        "--jobs",
        type=int,
        default=2,
        help="concurrent jackhmmer/nhmmer jobs (default: 2)",
    )
    ap.add_argument(
        "--cpu",
        type=int,
        default=0,
        help="CPU threads per job (default: 0 = auto)",
    )
    ap.add_argument(
        "--use-paths",
        action="store_true",
        help="write unpairedMsaPath/pairedMsaPath instead of inline A3M text (bumps version >= 2)",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="overwrite existing MSA fields instead of preserving them",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(args.input.read_text())
    if data.get("dialect") != "alphafold3":
        sys.exit(
            f"error: expected dialect='alphafold3', got {data.get('dialect')!r}"
        )
    out_data = copy.deepcopy(data)
    sequences = out_data.get("sequences")
    if not isinstance(sequences, list):
        sys.exit("error: input JSON 'sequences' must be a list")

    protein_seq_to_label: dict[str, str] = {}
    protein_queries: list[tuple[str, str]] = []
    rna_seq_to_label: dict[str, str] = {}
    rna_queries: list[tuple[str, str]] = []

    for item in sequences:
        if not isinstance(item, dict):
            continue
        if "protein" in item:
            entry = item["protein"]
            if _needs_protein_msa(entry, args.overwrite):
                seq = entry["sequence"]
                if seq not in protein_seq_to_label:
                    lbl = f"prot_{len(protein_queries)}_{af3_search.sanitize_label(_chain_label(entry))}"
                    protein_seq_to_label[seq] = lbl
                    protein_queries.append((lbl, seq))
        elif "rna" in item:
            entry = item["rna"]
            if _needs_rna_msa(entry, args.overwrite):
                seq = entry["sequence"]
                if seq not in rna_seq_to_label:
                    lbl = f"rna_{len(rna_queries)}_{af3_search.sanitize_label(_chain_label(entry))}"
                    rna_seq_to_label[seq] = lbl
                    rna_queries.append((lbl, seq))

    if protein_queries and args.protein_zafdb is None:
        sys.exit(
            "error: input JSON has protein chain(s) needing MSAs, but --protein-zafdb was not given"
        )
    if rna_queries and args.rna_zafdb is None:
        sys.exit(
            "error: input JSON has RNA chain(s) needing MSAs, but --rna-zafdb was not given"
        )

    prot_out = work_dir / "protein"
    if protein_queries:
        prot_fa = work_dir / "protein_queries.fa"
        _write_fasta(prot_fa, protein_queries)
        af3_search.log(
            f"af3_json: searching {len(protein_queries)} unique protein sequence(s)"
        )
        _run_search(
            zafdb=args.protein_zafdb,
            out_dir=prot_out,
            fasta_path=prot_fa,
            zafdb_bin=args.zafdb_bin,
            pdb_seqres=args.pdb_seqres,
            gpu=args.gpu,
            jobs=args.jobs,
            cpu=args.cpu,
        )

    rna_out = work_dir / "rna"
    if rna_queries:
        rna_fa = work_dir / "rna_queries.fa"
        _write_fasta(rna_fa, rna_queries)
        af3_search.log(
            f"af3_json: searching {len(rna_queries)} unique RNA sequence(s)"
        )
        _run_search(
            zafdb=args.rna_zafdb,
            out_dir=rna_out,
            fasta_path=rna_fa,
            zafdb_bin=args.zafdb_bin,
            pdb_seqres=None,
            gpu=args.gpu,
            jobs=args.jobs,
            cpu=args.cpu,
        )

    for item in sequences:
        if not isinstance(item, dict):
            continue
        if "protein" in item:
            entry = item["protein"]
            lbl = protein_seq_to_label.get(entry["sequence"])
            if lbl is None:
                continue
            unpaired_path = prot_out / lbl / "unpaired.a3m"
            if unpaired_path.is_file():
                _set_msa_field(
                    entry,
                    "unpairedMsa",
                    "unpairedMsaPath",
                    unpaired_path,
                    use_paths=args.use_paths,
                    overwrite=args.overwrite,
                )
            paired_path = prot_out / lbl / "paired.a3m"
            if paired_path.is_file():
                _set_msa_field(
                    entry,
                    "pairedMsa",
                    "pairedMsaPath",
                    paired_path,
                    use_paths=args.use_paths,
                    overwrite=args.overwrite,
                )
        elif "rna" in item:
            entry = item["rna"]
            lbl = rna_seq_to_label.get(entry["sequence"])
            if lbl is None:
                continue
            unpaired_path = rna_out / lbl / "unpaired.a3m"
            if unpaired_path.is_file():
                _set_msa_field(
                    entry,
                    "unpairedMsa",
                    "unpairedMsaPath",
                    unpaired_path,
                    use_paths=args.use_paths,
                    overwrite=args.overwrite,
                )

    if args.use_paths:
        out_data["version"] = max(int(out_data.get("version", 1)), 2)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out_data, indent=2) + "\n")
    af3_search.log(
        f"af3_json: wrote {args.output} "
        f"(proteins={len(protein_queries)}, rnas={len(rna_queries)}, "
        f"use_paths={args.use_paths}, version={out_data.get('version', 1)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
