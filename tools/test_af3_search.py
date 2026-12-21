"""Unit and end-to-end tests for tools/af3_search.py."""

from __future__ import annotations

import io
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import af3_json
import af3_search


class UnitTests(unittest.TestCase):
    def test_stockholm_to_a3m_removes_query_gaps_and_marks_insertions(self) -> None:
        sto = (
            "# STOCKHOLM 1.0\n"
            "#=GS hit1/1-6 DE sample protein\n"
            "query     AC-DEF\n"
            "hit1/1-6  ACGDeF\n"
            "//\n"
        )
        a3m = af3_search.convert_stockholm_to_a3m(io.StringIO(sto))
        self.assertEqual(
            a3m,
            ">query \nACDEF\n>hit1/1-6 sample protein\nACgDeF\n",
        )

    def test_stockholm_to_a3m_max_sequences_and_keep_gaps(self) -> None:
        sto = (
            "# STOCKHOLM 1.0\n"
            "#=GS h1 DE one\n"
            "#=GS h2 DE two\n"
            "query  A-C\n"
            "h1     AGC\n"
            "h2     A.C\n"
            "//\n"
        )
        a3m = af3_search.convert_stockholm_to_a3m(
            io.StringIO(sto), max_sequences=2, remove_first_row_gaps=False
        )
        self.assertEqual(a3m, ">query \nA-C\n>h1 one\nAGC\n")

    def test_merge_a3ms_deduplicates_ignoring_lowercase_insertions(self) -> None:
        a1 = ">query\nACDEF\n>h1\nACgDEF\n>h2\nACDEK\n"
        a2 = ">query\nACDEF\n>h3\nACDEF\n>h4\nACtDEK\n>h5\nACDER\n"
        merged = af3_search.merge_a3ms("ACDEF", [a1, a2], deduplicate=True)
        recs = af3_search.parse_a3m_records(merged)
        self.assertEqual([r[0] for r in recs], ["query", "h2", "h5"])
        self.assertEqual([r[1] for r in recs], ["ACDEF", "ACDEK", "ACDER"])

    def test_parse_queries_supports_label_single_and_multifasta(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            f1 = tmp / "alpha.fasta"
            f1.write_text(">ignored\nACDEFG\n")
            f2 = tmp / "beta.fa"
            f2.write_text(">x\nHIKLMN\n")
            multi = tmp / "multi.fa"
            multi.write_text(">q1 first desc\nPQRST\n>q2/1-5 second\nVWYA\n")

            qs = af3_search.parse_queries([f"custom={f1}", str(f2)], [multi])
            self.assertEqual(
                qs,
                [
                    ("custom", "ACDEFG"),
                    ("beta", "HIKLMN"),
                    ("q1", "PQRST"),
                    ("q2_1-5", "VWYA"),
                ],
            )
            with self.assertRaises(ValueError):
                af3_search.parse_queries([f"dup={f1}", f"dup={f2}"], [])


def _mutate(rng: random.Random, seq: str, rate: float) -> str:
    aa = "ACDEFGHIKLMNPQRSTVWY"
    return "".join(rng.choice(aa) if rng.random() < rate else c for c in seq)


def _mutate_nt(rng: random.Random, seq: str, rate: float) -> str:
    nt = "ACGU"
    return "".join(rng.choice(nt) if rng.random() < rate else c for c in seq)


def _revcomp_rna(seq: str) -> str:
    return seq.translate(str.maketrans("ACGU", "UGCA"))[::-1]


class EndToEndTests(unittest.TestCase):
    """Compare af3_search.py against full jackhmmer and verify template search."""

    def test_matches_full_jackhmmer_and_runs_pdb_seqres(self) -> None:
        if not (
            shutil.which("hmmbuild")
            and shutil.which("jackhmmer")
            and shutil.which("hmmsearch")
        ):
            self.skipTest("HMMER tools not found in PATH")
        zafdb_bin = af3_search.DEFAULT_ZAFDB_BIN
        if not zafdb_bin.is_file():
            self.skipTest(f"zafdb binary not built at {zafdb_bin}")

        rng = random.Random(42)
        aa = "ACDEFGHIKLMNPQRSTVWY"
        q1 = "".join(rng.choice(aa) for _ in range(90))
        q2 = "".join(rng.choice(aa) for _ in range(60))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dbs: dict[str, Path] = {}
            for name in af3_search.DBS:
                p = tmp / f"{name}.fa"
                lines: list[str] = []
                # Plant homologs and shared sequences across databases.
                for i in range(6):
                    lines.append(f">{name}_q1_{i} homolog {i}\n{_mutate(rng, q1, 0.15)}\n")
                for i in range(4):
                    lines.append(f">{name}_q2_{i} homolog {i}\n{_mutate(rng, q2, 0.15)}\n")
                # Plant decoys.
                for i in range(200):
                    decoy = "".join(rng.choice(aa) for _ in range(rng.randint(40, 150)))
                    lines.append(f">{name}_decoy_{i}\n{decoy}\n")
                p.write_text("".join(lines))
                dbs[name] = p

            pdb_seqres = tmp / "pdb_seqres.fa"
            pdb_seqres.write_text(
                f">1abc_A mol:protein length:90\n{_mutate(rng, q1, 0.2)}\n"
                f">2def_B mol:protein length:60\n{_mutate(rng, q2, 0.2)}\n"
                + "".join(
                    f">{i:04d}_A mol:protein\n"
                    + "".join(rng.choice(aa) for _ in range(80))
                    + "\n"
                    for i in range(50)
                )
            )

            store = tmp / "store"
            subprocess.run(
                [
                    str(zafdb_bin),
                    "build",
                    "--out",
                    str(store),
                    "--capacity-log2",
                    "14",
                    *[f"{name}={path}" for name, path in dbs.items()],
                ],
                check=True,
                stderr=subprocess.DEVNULL,
            )

            multi_q = tmp / "queries.fa"
            multi_q.write_text(f">prot1\n{q1}\n>prot2\n{q2}\n")

            # Reference full jackhmmer runs.
            ref = tmp / "ref"
            for label, seq in (("prot1", q1), ("prot2", q2)):
                qfa = ref / label / "query.fasta"
                qfa.parent.mkdir(parents=True, exist_ok=True)
                qfa.write_text(f">query\n{seq}\n")
                for name, db_path in dbs.items():
                    d = ref / label / name
                    d.mkdir(parents=True, exist_ok=True)
                    subprocess.run(
                        [
                            "jackhmmer",
                            "-o",
                            "/dev/null",
                            "-A",
                            str(d / "hits.sto"),
                            *af3_search.AF3_JACKHMMER_FLAGS,
                            "--cpu",
                            "2",
                            "--tblout",
                            str(d / "hits.tbl"),
                            str(qfa),
                            str(db_path),
                        ],
                        check=True,
                    )

            modes = [("cpu", [])]
            if sys.platform == "darwin":
                modes.append(("gpu", ["--gpu"]))

            for mode_name, extra_flags in modes:
                with self.subTest(mode=mode_name):
                    out = tmp / f"out_{mode_name}"
                    rc = af3_search.main(
                        [
                            "--zafdb",
                            str(store),
                            "--out",
                            str(out),
                            "--fasta",
                            str(multi_q),
                            "--pdb-seqres",
                            str(pdb_seqres),
                            "--compare",
                            str(ref),
                            "--jobs",
                            "2",
                            "--cpu",
                            "2",
                            *extra_flags,
                        ]
                    )
                    self.assertEqual(rc, 0)
                    summary = json.loads((out / "summary.json").read_text())
                    self.assertEqual(len(summary["searches"]), 8)
                    for s in summary["searches"]:
                        self.assertTrue(s["tbl_identical"], s)
                        self.assertTrue(s["sto_identical"], s)
                    self.assertEqual(len(summary["templates"]), 2)
                    for label in ("prot1", "prot2"):
                        self.assertGreater(
                            summary["a3m"][label]["unpaired_sequences"], 1
                        )
                        self.assertGreater(summary["a3m"][label]["paired_sequences"], 1)
                        self.assertTrue((out / label / "unpaired.a3m").is_file())
                        self.assertTrue((out / label / "paired.a3m").is_file())
                        self.assertTrue(
                            (out / label / "pdb_seqres" / "hits.a3m").is_file()
                        )
                        self.assertGreater(
                            len(af3_search.tbl_rows(out / label / "pdb_seqres" / "hits.tbl")),
                            0,
                        )

    def test_matches_full_nhmmer_rna(self) -> None:
        if not (
            shutil.which("hmmbuild")
            and shutil.which("nhmmer")
            and shutil.which("hmmalign")
        ):
            self.skipTest("HMMER RNA tools not found in PATH")
        zafdb_bin = af3_search.DEFAULT_ZAFDB_BIN
        if not zafdb_bin.is_file():
            self.skipTest(f"zafdb binary not built at {zafdb_bin}")

        rng = random.Random(101)
        nt = "ACGU"
        q_long = "".join(rng.choice(nt) for _ in range(85))
        q_short = "".join(rng.choice(nt) for _ in range(38))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dbs: dict[str, Path] = {}
            for name in af3_search.RNA_DBS:
                p = tmp / f"{name}.fa"
                lines: list[str] = []
                # Forward hits (including DNA 'T' form), reverse-complement hits, and N/I synonyms.
                for i in range(4):
                    h = _mutate_nt(rng, q_long, 0.08)
                    if i % 2 == 0:
                        h = h.replace("U", "T")
                    if i == 1:
                        h = "NNN" + h + "III"
                    lines.append(f">{name}_qlong_fwd_{i} desc {i}\n{h}\n")
                for i in range(3):
                    rc = _revcomp_rna(_mutate_nt(rng, q_long, 0.08))
                    if name == "nt_rna":
                        rc = rc.replace("U", "T")
                    lines.append(f">{name}_qlong_rc_{i}\n{rc}\n")
                for i in range(3):
                    h = _mutate_nt(rng, q_short, 0.05)
                    lines.append(f">{name}_qshort_fwd_{i}\n{h}\n")
                for i in range(2):
                    rc = _revcomp_rna(_mutate_nt(rng, q_short, 0.05))
                    lines.append(f">{name}_qshort_rc_{i}\n{rc}\n")
                # Random decoys.
                for i in range(150):
                    decoy = "".join(rng.choice(nt) for _ in range(rng.randint(40, 200)))
                    lines.append(f">{name}_decoy_{i}\n{decoy}\n")
                p.write_text("".join(lines))
                dbs[name] = p

            store = tmp / "rna_store"
            subprocess.run(
                [
                    str(zafdb_bin),
                    "build",
                    "--alphabet",
                    "rna",
                    "--out",
                    str(store),
                    "--capacity-log2",
                    "14",
                    *[f"{name}={path}" for name, path in dbs.items()],
                ],
                check=True,
                stderr=subprocess.DEVNULL,
            )

            multi_q = tmp / "rna_queries.fa"
            multi_q.write_text(f">rna_long\n{q_long}\n>rna_short\n{q_short}\n")

            # Reference full nhmmer --rna runs.
            ref = tmp / "ref_rna"
            for label, seq in (("rna_long", q_long), ("rna_short", q_short)):
                qfa = ref / label / "query.fasta"
                qfa.parent.mkdir(parents=True, exist_ok=True)
                qfa.write_text(f">query\n{seq}\n")
                f3 = "0.02" if len(seq) < 50 else "0.00001"
                for name, db_path in dbs.items():
                    d = ref / label / name
                    d.mkdir(parents=True, exist_ok=True)
                    subprocess.run(
                        [
                            "nhmmer",
                            "-o",
                            "/dev/null",
                            "--noali",
                            "--cpu",
                            "2",
                            "-E",
                            "0.001",
                            "--rna",
                            "-A",
                            str(d / "hits.sto"),
                            "--F3",
                            f3,
                            "--tblout",
                            str(d / "hits.tbl"),
                            str(qfa),
                            str(db_path),
                        ],
                        check=True,
                    )

            modes = [("cpu", [])]
            if sys.platform == "darwin":
                modes.append(("gpu", ["--gpu"]))

            for mode_name, extra_flags in modes:
                with self.subTest(mode=mode_name):
                    out = tmp / f"out_rna_{mode_name}"
                    rc = af3_search.main(
                        [
                            "--zafdb",
                            str(store),
                            "--out",
                            str(out),
                            "--fasta",
                            str(multi_q),
                            "--compare",
                            str(ref),
                            "--jobs",
                            "2",
                            "--cpu",
                            "2",
                            *extra_flags,
                        ]
                    )
                    self.assertEqual(rc, 0)
                    summary = json.loads((out / "summary.json").read_text())
                    self.assertEqual(summary["alphabet"], "rna")
                    self.assertEqual(len(summary["searches"]), 6)
                    for s in summary["searches"]:
                        self.assertTrue(s["tbl_identical"], s)
                        self.assertTrue(s["sto_identical"], s)
                    for label, qseq in (("rna_long", q_long), ("rna_short", q_short)):
                        self.assertGreater(
                            summary["a3m"][label]["unpaired_sequences"], 1
                        )
                        a3m_path = out / label / "unpaired.a3m"
                        self.assertTrue(a3m_path.is_file())
                        recs = af3_search.parse_a3m_records(a3m_path.read_text())
                        self.assertEqual(recs[0][1], qseq)
                        for _, seq in recs:
                            # Aligned width (uppercase + '-') must equal query length.
                            ungapped_ins = af3_search._LOWER_RE.sub("", seq)
                            self.assertEqual(len(ungapped_ins), len(qseq))

    def test_af3_json_mixed_protein_rna_inline_and_paths(self) -> None:
        if not (
            shutil.which("hmmbuild")
            and shutil.which("jackhmmer")
            and shutil.which("nhmmer")
            and shutil.which("hmmalign")
        ):
            self.skipTest("HMMER tools not found in PATH")
        zafdb_bin = af3_search.DEFAULT_ZAFDB_BIN
        if not zafdb_bin.is_file():
            self.skipTest(f"zafdb binary not built at {zafdb_bin}")

        rng = random.Random(303)
        aa = "ACDEFGHIKLMNPQRSTVWY"
        nt = "ACGU"
        p_seq = "".join(rng.choice(aa) for _ in range(70))
        p_keep = "".join(rng.choice(aa) for _ in range(50))
        r_seq = "".join(rng.choice(nt) for _ in range(75))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            prot_fa = tmp / "uniref90.fa"
            prot_fa.write_text(
                f">p_hit\n{_mutate(rng, p_seq, 0.1)}\n"
                + "".join(
                    f">p_d{i}\n{''.join(rng.choice(aa) for _ in range(70))}\n"
                    for i in range(60)
                )
            )
            uniprot_fa = tmp / "uniprot.fa"
            uniprot_fa.write_text(
                f">u_hit\n{_mutate(rng, p_seq, 0.1)}\n"
                + "".join(
                    f">u_d{i}\n{''.join(rng.choice(aa) for _ in range(70))}\n"
                    for i in range(60)
                )
            )
            rna_fa = tmp / "rfam.fa"
            rna_fa.write_text(
                f">r_hit\n{_mutate_nt(rng, r_seq, 0.05)}\n"
                + "".join(
                    f">r_d{i}\n{''.join(rng.choice(nt) for _ in range(80))}\n"
                    for i in range(60)
                )
            )

            prot_store = tmp / "prot_store"
            rna_store = tmp / "rna_store"
            subprocess.run(
                [
                    str(zafdb_bin),
                    "build",
                    "--out",
                    str(prot_store),
                    "--capacity-log2",
                    "12",
                    f"uniprot={uniprot_fa}",
                    f"uniref90={prot_fa}",
                ],
                check=True,
                stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                [
                    str(zafdb_bin),
                    "build",
                    "--alphabet",
                    "rna",
                    "--out",
                    str(rna_store),
                    "--capacity-log2",
                    "12",
                    f"rfam={rna_fa}",
                ],
                check=True,
                stderr=subprocess.DEVNULL,
            )

            input_json = tmp / "in.json"
            payload = {
                "name": "mixed_test",
                "modelSeeds": [1],
                "dialect": "alphafold3",
                "version": 1,
                "bondedAtomPairs": [[["A", 1, "CA"], ["L", 1, "C1"]]],
                "sequences": [
                    {"protein": {"id": ["A", "B"], "sequence": p_seq}},
                    {"protein": {"id": "C", "sequence": p_seq}},
                    {
                        "protein": {
                            "id": "P",
                            "sequence": p_keep,
                            "unpairedMsa": ">custom\n" + p_keep + "\n",
                            "pairedMsa": "",
                        }
                    },
                    {"rna": {"id": ["D", "E"], "sequence": r_seq}},
                    {"dna": {"id": "F", "sequence": "ACGTACGT"}},
                    {"ligand": {"id": "L", "ccdCodes": ["ATP"]}},
                ],
            }
            input_json.write_text(json.dumps(payload))

            # Inline mode.
            out_inline = tmp / "out_inline.json"
            rc = af3_json.main(
                [
                    "--input",
                    str(input_json),
                    "--output",
                    str(out_inline),
                    "--work-dir",
                    str(tmp / "work_inline"),
                    "--protein-zafdb",
                    str(prot_store),
                    "--rna-zafdb",
                    str(rna_store),
                    "--jobs",
                    "2",
                    "--cpu",
                    "2",
                ]
            )
            self.assertEqual(rc, 0)
            res = json.loads(out_inline.read_text())
            self.assertEqual(res["version"], 1)
            self.assertEqual(res["bondedAtomPairs"], payload["bondedAtomPairs"])
            seqs = res["sequences"]
            # Homomer and duplicate chain share identical MSAs.
            self.assertIn(">p_hit", seqs[0]["protein"]["unpairedMsa"])
            self.assertIn(">u_hit", seqs[0]["protein"]["pairedMsa"])
            self.assertEqual(
                seqs[0]["protein"]["unpairedMsa"], seqs[1]["protein"]["unpairedMsa"]
            )
            # Pre-populated chain preserved without --overwrite.
            self.assertEqual(seqs[2]["protein"]["unpairedMsa"], ">custom\n" + p_keep + "\n")
            self.assertEqual(seqs[2]["protein"]["pairedMsa"], "")
            # Only 1 unique protein was searched (p_keep skipped).
            self.assertEqual(
                len(list((tmp / "work_inline" / "protein").glob("prot_*"))), 1
            )
            # RNA populated, DNA/ligand preserved untouched.
            self.assertIn(">r_hit", seqs[3]["rna"]["unpairedMsa"])
            self.assertEqual(seqs[4], {"dna": {"id": "F", "sequence": "ACGTACGT"}})
            self.assertEqual(seqs[5], {"ligand": {"id": "L", "ccdCodes": ["ATP"]}})

            # --use-paths + --overwrite mode.
            out_paths = tmp / "out_paths.json"
            rc = af3_json.main(
                [
                    "--input",
                    str(input_json),
                    "--output",
                    str(out_paths),
                    "--work-dir",
                    str(tmp / "work_paths"),
                    "--protein-zafdb",
                    str(prot_store),
                    "--rna-zafdb",
                    str(rna_store),
                    "--jobs",
                    "2",
                    "--cpu",
                    "2",
                    "--use-paths",
                    "--overwrite",
                ]
            )
            self.assertEqual(rc, 0)
            res_p = json.loads(out_paths.read_text())
            self.assertEqual(res_p["version"], 2)
            p0 = res_p["sequences"][0]["protein"]
            self.assertNotIn("unpairedMsa", p0)
            self.assertNotIn("pairedMsa", p0)
            self.assertTrue(Path(p0["unpairedMsaPath"]).is_file())
            self.assertTrue(Path(p0["pairedMsaPath"]).is_file())
            p_over = res_p["sequences"][2]["protein"]
            self.assertNotIn("unpairedMsa", p_over)
            self.assertTrue(Path(p_over["unpairedMsaPath"]).is_file())
            r0 = res_p["sequences"][3]["rna"]
            self.assertNotIn("unpairedMsa", r0)
            self.assertTrue(Path(r0["unpairedMsaPath"]).is_file())


if __name__ == "__main__":
    unittest.main()
