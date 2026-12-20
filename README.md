# Cuckoo-Failure

This C++ implementation of *Exact Failure Probabilities for d-Choice Cuckoo
Hashing* computes the exact probability `p_fail = N_bad / Q^n` that `n` items
admit no valid placement. Each item independently samples its candidates
from `Q` equally likely outcomes.

| Model | Candidates per item | `Q` |
| --- | --- | --- |
| One table (Section 3) | A uniform subset of `d` distinct slots | `C(M,d)` |
| One table with replacement (Section 3.4) | `d` independent uniform draws | `M^d` |
| Separate tables (Section 4) | One uniform slot in each table | `m_1 ... m_d` |

A stash of size `s` can hold any `s` items (Section 5). Failure occurs when
fewer than `t = n - s` items can be matched to ordinary slots. The sampling
space and denominator `Q^n` stay the same.

## Algorithms

| paper | function | time for fixed `d` and `s` |
| --- | --- | --- |
| Sec. 3.2, forward recurrence `F[l, b]` | `one_table_forward` (`single_table.hpp`) | `O(n^4)` |
| Sec. 3.3, suffix table `V[p, v]` with shared inner sums | `build_one_table_suffix_cubic` | `O(t^3)` |
| Sec. 3.3, both stages as `1/k`-convolutions via NTT | `build_one_table_suffix_ntt` | `O(t^2 log(t+1))` |
| Sec. 4.2, forward recurrence `F_d[l, b]` | `separate_forward` (`separate_tables.hpp`) | `O(n^{2d+2})` |
| Sec. 4.3, suffix table over `(p, v)` | `build_separate_suffix` | `O(t^{d+2})` |

All five functions take an optional last argument `int stash = 0`. Pass
the maximum item count to the builder and the actual item count to `nbad`.
Both counts include items that may use the stash. For a fixed modulus,
sampling rule and stash size, one suffix table serves multiple queries.

```cpp
cuckoo::Mint::set_mod(998244353u);
auto table = cuckoo::build_one_table_suffix_ntt(256, {3, false}, 12);
auto a = table.nbad(256, 308).val();  // N_bad modulo 998244353
auto b = table.nbad(128, 160).val();
```

For separate tables, pass the number of tables to the builder and their
lengths to `nbad`. For example, `cuckoo::build_separate_suffix(6, 2, 2).nbad(6, {2, 3})`
counts failures for six items, two tables of lengths two and three, and a
stash of size two.

For a fixed `s`, row `p` represents `p+s` remaining items. Scaling each row
by `1/C(p+s,s)` preserves the two convolutions. The initial block restores
the factor `C(n,s)`. With factorials tabulated, `nbad(n, M)` costs `O(t^2)`
and `nbad(n, m)` costs `O(t^{d+1})`. The implementations also tabulate
factorials through `max(n,M)` for each query. The separate-table algorithm
evaluates the convolution with generating function `-log(1 - sigma)`,
`sigma = x_1 + ... + x_d`, by Horner's rule. See the header comments for
the formulas.

The command-line tool computes residues modulo 32-bit primes, reconstructs
`N_bad` exactly by Chinese remaindering and prints `p_fail`.

## Build and check

```sh
make             # bin/check and bin/cuckoo_fail (C++17 compiler)
make check       # brute force, cross-checks, closed forms, stash boundaries and CRT
make check-fast  # compare the batch engine against exact CLI counts (Python 3)
```

## Large batches

[`fast/`](fast/README.md) implements the one-table NTT algorithm for distinct
choices, with a fixed stash size per batch. It supports scalar CPU
(`make fast`), AVX-512 IFMA (`make fast-ifma`) and CUDA (`make fast-gpu`).
All three produce the same residues for a given set of primes.
`fast/post_gmp.py` reconstructs `N_bad` and reports `p_fail`. Runs can be
split over nodes or GPUs by prime range and resumed.

## Usage

```
cuckoo_fail single   -n N -M M -d D [-s S] [--replacement] [--algo forward|cubic|ntt] [--exact] [--mod P]
cuckoo_fail separate -n N -m m1,...,md [-s S] [--algo forward|suffix] [--exact] [--mod P]
```

```
$ ./bin/cuckoo_fail single -n 20 -M 40 -d 3
one table: n=20 items, M=40 slots, d=3 choices, uniform d-subset of candidate slots
algorithm: ntt;  outcomes Q^n = 2^265.406
primes: 10 (product 2^311.3)  time: 0.004 s
p_fail = 2.328850077437917e-07
log2(p_fail) = -22.033879,  log10(p_fail) = -6.632858
```

`--exact` also prints `N_bad` and `Q^n` in decimal. `--mod P` reports
`N_bad mod P` from a single run. On one core, one table `n=200, M=400, d=3` takes
5 s with `ntt`. Separate tables `n=40, m=(30,30,30)` take 2.3 s.

Use `-s S` or `--stash S` for any of the three models. Omitting the option
gives `s = 0`. In the first example below, three of the five items must be
matched to ordinary slots. This fails exactly when all five choose the same
pair, giving `N_bad = 6` out of `6^5 = 7776` outcomes.

```sh
./bin/cuckoo_fail single -n 5 -M 4 -d 2 -s 2 --exact
./bin/cuckoo_fail single -n 256 -M 308 -d 3 --stash 12 --replacement
./bin/cuckoo_fail separate -n 6 -m 2,3 -s 2 --algo suffix --exact
```

All models require `0 <= s < n < M + s`, where `M` excludes the stash and is the
sum of the ordinary lengths for separate tables. Require `d >= 1`, `d <= M`
for distinct candidates, and positive table lengths. For `--mod P`, choose
an odd prime above `max(n,M)`. For NTT, `P - 1` must also be divisible by
`next_pow2(n - s)`. Brute-force checks use up to 62 ordinary slots and
require the outcome counts and factorials to fit in 64 bits.
