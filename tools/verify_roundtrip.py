"""Check that `zafdb dump` reproduces a source FASTA after Easel-style normalization.

Usage: zafdb dump DIR NAME | python3 -I tools/verify_roundtrip.py SOURCE.fasta [--count-unique]

Normalization: header kept verbatim; sequence lines joined, digits/space/tab/CR
removed, letters upper-cased, '.' and '_' mapped to '-'.
"""

import hashlib
import sys

DROP = str.maketrans("", "", "0123456789 \t\r")
GAP = str.maketrans("._", "--")


def records(lines):
    header = None
    parts = []
    for line in lines:
        if line.startswith(">"):
            if header is not None:
                yield header, "".join(parts)
            header = line[1:].rstrip("\n")
            parts = []
        elif header is not None:
            parts.append(line.rstrip("\n").translate(DROP).upper().translate(GAP))
    if header is not None:
        yield header, "".join(parts)


def main():
    source = sys.argv[1]
    count_unique = "--count-unique" in sys.argv[2:]
    seen = set()
    n = 0
    with open(source) as src:
        dumped = records(sys.stdin)
        for expected in records(src):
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
