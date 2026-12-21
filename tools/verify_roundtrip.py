"""Check that `zafdb dump` reproduces a source FASTA after Easel-style normalization.

Usage: zafdb dump DIR NAME | python3 -I tools/verify_roundtrip.py SOURCE.fasta [--count-unique] [--alphabet amino|rna]

Normalization: header kept verbatim; sequence lines joined, digits/space/tab/CR
removed, letters upper-cased, '.' and '_' mapped to '-'. For `--alphabet rna`,
'T' maps to 'U', 'X' to 'N', and 'I' to 'A' (matching Easel eslRNA).
"""

import hashlib
import sys

DROP = str.maketrans("", "", "0123456789 \t\r")
GAP = str.maketrans("._", "--")
RNA_SYN = str.maketrans("._TXI", "--UNA")


def records(lines, table):
    header = None
    parts = []
    for line in lines:
        if line.startswith(">"):
            if header is not None:
                yield header, "".join(parts)
            header = line[1:].rstrip("\n")
            parts = []
        elif header is not None:
            parts.append(line.rstrip("\n").translate(DROP).upper().translate(table))
    if header is not None:
        yield header, "".join(parts)


def main():
    source = sys.argv[1]
    args = sys.argv[2:]
    count_unique = "--count-unique" in args
    alphabet = "amino"
    if "--alphabet" in args:
        idx = args.index("--alphabet")
        alphabet = args[idx + 1]
    if alphabet not in ("amino", "rna"):
        sys.exit(f"unsupported alphabet: {alphabet}")
    table = RNA_SYN if alphabet == "rna" else GAP
    seen = set()
    n = 0
    with open(source) as src:
        dumped = records(sys.stdin, table)
        for expected in records(src, table):
            got = next(dumped, None)
            if got != expected:
                sys.exit(
                    f"mismatch at record {n}: expected {expected[0][:60]!r}, got {got and got[0][:60]!r}"
                )
            if count_unique:
                seen.add(hashlib.blake2b(expected[1].encode(), digest_size=16).digest())
            n += 1
        if next(dumped, None) is not None:
            sys.exit(f"dump has extra records after {n}")
    print(f"ok records={n}" + (f" unique={len(seen)}" if count_unique else ""))


if __name__ == "__main__":
    main()
