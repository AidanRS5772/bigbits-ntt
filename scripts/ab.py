#!/usr/bin/env python3
"""Two builds' figure, or one build's under two settings, taken in turn.

    scripts/ab.py A B KIND N[,N...] [--pairs 7] [--threads 8] [--a-env K=V] [--b-env K=V]
    scripts/ab.py A B @one            # the one-thread matrix
    scripts/ab.py A B @pool           # the pool's, every gate open

A and B are builds made by scripts/snap.sh (their names) or paths to test binaries; they may
be the same build, told apart by --a-env and --b-env. KIND and N are `profile_one`'s NTT_ONE
and NTT_N. Each pair is one run of each, in alternating order, and the answer is the median of
B's time over A's with its quartiles: what else the machine is doing, and how warm it is,
falls on both sides of a pair alike. One run of each is not a comparison on a machine that is
doing anything else, and on a pool it is not one at all (2 to 8% a run on the M1).
"""
import argparse, os, statistics, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The matrices: (kind, n, threads). The pool's rows open every gate (`gated64`, `*_gated`).
ONE = (
    [("convolution64", n, 0) for n in (64, 4096, 8192, 65536, 131072, 1 << 20, 1 << 21, 1 << 22, 15 << 16, 3 << 19)]
    + [("convolution", n, 0) for n in (64, 4096, 65536, 1 << 20, 15 << 16)]
    + [("wide_product", n, 0) for n in (32768, 1 << 19, 1 << 20)]
    + [("pool_product", n, 0) for n in (4096, 65536, 1 << 20)]
    + [("crt64", 65536, 0), ("crt5", 65536, 0)]
)
POOL = (
    [("gated64", n, 8) for n in (1 << 20, 1 << 21, 1 << 22, 1 << 23, 15 << 16)]
    + [("gated", n, 8) for n in (1 << 18, 1 << 20, 15 << 16)]
    + [("wide_product_gated", n, 8) for n in (32768, 1 << 19, 1 << 20, 1 << 21, 1 << 22)]
    + [("pool_product_gated", n, 8) for n in (32768, 1 << 20)]
    + [("wide_product_gated", 1 << 20, t) for t in (4, 2)]
)


def binary(build):
    named = os.path.join(ROOT, "target", "ab", build, "bin.txt")
    if os.path.exists(named):
        return open(named).read().strip()
    if os.path.exists(build):
        return build
    sys.exit(f"{build}: no build of that name (scripts/snap.sh {build}) and no such file")


def pairs_of(text):
    return dict(kv.split("=", 1) for kv in text or [])


def one(exe, kind, n, threads, extra):
    env = {**os.environ, "NTT_ONE": kind, "NTT_N": str(n), **extra}
    if threads:
        env["RAYON_NUM_THREADS"] = str(threads)
    out = subprocess.run([exe, "profile::profile_one", "--exact", "--ignored", "--nocapture"],
                         env=env, capture_output=True, text=True).stdout
    for line in out.splitlines():
        f = line.split()
        if len(f) == 4 and f[0] == "one":
            return float(f[3])
    sys.exit(f"no figure from {exe} for {kind} {n}: {out[-300:]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("kind", help="profile_one's NTT_ONE, or @one / @pool for a matrix")
    ap.add_argument("sizes", nargs="?", default="", help="NTT_N, comma separated")
    ap.add_argument("--pairs", type=int, default=7)
    ap.add_argument("--threads", type=int, default=0, help="RAYON_NUM_THREADS for both sides")
    ap.add_argument("--a-env", action="append", metavar="K=V")
    ap.add_argument("--b-env", action="append", metavar="K=V")
    args = ap.parse_args()
    exe = (binary(args.a), binary(args.b))
    env = (pairs_of(args.a_env), pairs_of(args.b_env))
    if args.kind in ("@one", "@pool"):
        rows = ONE if args.kind == "@one" else POOL
    else:
        rows = [(args.kind, int(n), args.threads) for n in args.sizes.split(",")]
    for kind, n, threads in rows:
        ta, tb = [], []
        for i in range(args.pairs):
            for side in ((0, 1) if i % 2 == 0 else (1, 0)):
                (ta, tb)[side].append(one(exe[side], kind, n, threads, env[side]))
        r = sorted(b / a for a, b in zip(ta, tb))
        med, q = statistics.median(r), len(r) // 4
        say = f"{1 / med:.3f}x faster" if med < 1 else f"{(med - 1) * 100:.1f}% slower"
        print(f"{kind:>20} {n:>9} {threads or 1}t  A {min(ta):>13.1f} ns  B {min(tb):>13.1f} ns"
              f"   median of pairs {med:.3f} [{r[q]:.3f}..{r[-1 - q]:.3f}]  {say}", flush=True)


if __name__ == "__main__":
    main()
