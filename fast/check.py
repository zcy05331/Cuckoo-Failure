#!/usr/bin/env python3
"""Compare batch residues with exact counts from cuckoo_fail. Run from the repo root."""
import argparse
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def run(*args, reject=False):
    proc = subprocess.run(list(map(str, args)), text=True, capture_output=True)
    if (proc.returncode != 0) != reject:
        raise RuntimeError(f"{proc.args}: exit {proc.returncode}\n{proc.stderr}")
    return proc.stdout


def exact(*args):
    out = run(cli, *args, "--exact")
    num = re.search(r"^N_bad = (\d+)$", out, re.MULTILINE)
    den = re.search(r"^Q\^n\s+= (\d+)$", out, re.MULTILINE)
    assert num and den, out
    return int(num[1]), int(den[1])


def check_cli():
    # With t=3 and two distinct candidates, failure means every pair is the same.
    for algo in ("forward", "cubic", "ntt"):
        assert exact("single", "-n", 5, "-M", 4, "-d", 2, "-s", 2, "--algo", algo) == (6, 6**5)
        assert exact("single", "-n", 4, "-M", 3, "-d", 2, "--stash", 2,
                     "--replacement", "--algo", algo) == (3, 3**8)
    for algo in ("forward", "suffix"):
        assert exact("separate", "-n", 5, "-m", "2,2", "-s", 2, "--algo", algo) == (4, 4**5)
    assert exact("single", "-n", 5, "-M", 3, "-d", 2, "-s", 4) == (0, 3**5)
    args = ("single", "-n", 10, "-M", 5, "-d", 2, "-s", 6)
    num, den = exact(*args)
    assert den == 10**10 and f"N_bad mod 13 = {num % 13} " in run(cli, *args, "--mod", 13)
    for s in ("-1", "x", "1.5", "2147483648", "2", "5"):
        run(cli, "single", "-n", 5, "-M", 3, "-d", 2, "--stash", s, reject=True)
    run(cli, "separate", "-n", 5, "-m", "1,2", "-s", 2, reject=True)


def check_batch(d, s, queries):
    expected = {}
    for n, M in queries:
        num, den = exact("single", "-n", n, "-M", M, "-d", d, "-s", s)
        assert den == math.comb(M, d)**n
        expected[n, M] = num, den
    with tempfile.TemporaryDirectory() as tmp:
        qfile, out = Path(tmp) / "queries", Path(tmp) / "out"
        qfile.write_text("".join(f"{n} {M}\n" for n, M in queries))
        args = (opts.binary, d, qfile, 0, 32, "--batch", 3)
        lines = run(*args, "--stash", s)
        primes = {q: {} for q in queries}
        for line in lines.splitlines():
            i, p, n, M, r, *tag = map(int, line.split())
            assert tag == ([s] if s else [])
            assert expected[n, M][0] % p == r, (d, s, n, M, i)
            assert i not in primes[n, M]
            primes[n, M][i] = p
        for q, ps in primes.items():
            assert sorted(ps) == list(range(len(ps))) and math.prod(ps.values()) > expected[q][1]
        if s == 0:
            assert run(*args) == lines
        # A partial prime range can be resumed only for the same stash size.
        run(opts.binary, d, qfile, 0, 1, "-s", s, "--out", out)
        run(*args, "-s", s, "--out", out)
        assert out.read_text() == lines
        run(*args, "-s", s, "--out", out)
        run(*args, "-s", max(0, s - 1) if s else 1, "--out", out, reject=True)
        assert out.read_text() == lines
        if opts.post:
            post = (sys.executable, "fast/post_gmp.py", d, out, "--pbits", opts.pbits)
            run(*post, "--dump", tmp)
            run(*post, "--stash", s + 1, reject=True)
            for (n, M), (num, _) in expected.items():
                suffix = f"_s{s}" if s else ""
                path = Path(tmp) / f"N_{n}_{M}{suffix}.txt"
                assert path.read_text().splitlines()[0] == f"N_bad={num}"
    print(f"d={d} s={s}: {len(queries)} exact counts, residues and resume checks passed")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run with assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", nargs="?", default="bin/cuckoo_fast_cpu")
    parser.add_argument("--pbits", type=int, default=49)
    parser.add_argument("--post", action="store_true", help="also check post_gmp.py (requires gmpy2)")
    opts = parser.parse_args()
    cli = "bin/cuckoo_fail"
    check_cli()
    check_batch(3, 0, [(4, 5), (16, 21), (32, 40)])
    check_batch(1, 3, [(4, 2)])
    check_batch(2, 4, [(5, 2), (7, 4), (9, 7), (20, 17)])
    check_batch(3, 2, [(6, 5), (18, 24), (34, 35), (35, 41)])
    check_batch(3, 12, [(15, 4), (33, 40), (76, 65)])
