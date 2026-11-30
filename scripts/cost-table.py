#!/usr/bin/env python3
"""The rows of a target's NTT_COSTS (src/preset.rs) from runs of `profile_costs`.

    for i in 1 2 3; do
      NTT_ROUNDS=30 cargo test --release profile_costs -- --ignored --nocapture > costs_$i.txt
    done
    python3 scripts/cost-table.py costs_*.txt

Each entry is the least of the runs'. Each row is then made to fall to its least entry and
rise from it, which is what a convolution's cost a point does (fixed costs spread over more
points, then caches left behind) and takes out what a busy machine put in. Paste the rows
over the target's table, then rerun `pool_search`, as the pool depends on the costs.
"""
import re
import sys

# The pool's odd parts (`NTT_ODD_PARTS`), a row each.
ODD = [1, 3, 5, 9, 15, 27]


def rising(row):
    """The nearest sequence to `row` that never falls (pooling the neighbours that do)."""
    blocks = []
    for x in row:
        blocks.append([x, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            (a, m), (b, n) = blocks[-2], blocks[-1]
            blocks[-2:] = [[(a * m + b * n) / (m + n), m + n]]
    return [x for x, n in blocks for _ in range(n)]


def main(paths):
    runs = []
    for path in paths:
        rows = [
            [int(x) for x in re.findall(r"\d+", line.split("[", 1)[1].split("]")[0])]
            for line in open(path)
            if line.startswith("costs") and "[" in line
        ]
        if len(rows) != len(ODD) or any(len(row) != 25 for row in rows):
            sys.exit(f"{path}: not the output of profile_costs")
        runs.append(rows)
    for i, odd in enumerate(ODD):
        row = [min(run[i][k] for run in runs) for k in range(25)]
        least = row.index(min(row))
        fall = rising(row[: least + 1][::-1])[::-1]
        row = [round(x) for x in fall[:-1] + rising(row[least:])]
        print(f"    [{', '.join(map(str, row))}], // {odd} 2^k")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
