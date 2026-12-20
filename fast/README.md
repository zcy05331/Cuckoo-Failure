# fast/ — 64-bit batch engine (CUDA, host, AVX-512 IFMA)

`cuckoo_fast.cu` implements the one-table algorithm for distinct choices with an
optional stash (Sections 3.3 and 5). All three builds use 64-bit residues and
produce identical output for the same primes.

| build | command | notes |
|---|---|---|
| CUDA | `make fast-gpu` (nvcc) | convolutions in three shared-memory kernels; several primes per launch |
| host | `make fast` | portable scalar code, used as the reference |
| host + IFMA | `make fast-ifma` | hot loops in AVX-512 IFMA, 8 residues per instruction |

```
cuckoo_fast D QUERIES FIRST COUNT [-s S] [--batch B] [--out FILE]
```

- `QUERIES` has one `n M` pair per line. `-s S` or `--stash S` sets the stash
  size for the whole batch. Use `0 <= s < n < M + s` and `1 <= D <= M`.
  Output lines are `i p n M residue` when `s = 0` (the default) and
  `i p n M residue s` otherwise. The prime index `i` follows a fixed list,
  largest first, of primes below 2^50 with 2^20 | p - 1.
- A query is evaluated for prime `i` only if `i < need(n, M)`, the number of primes whose
  product exceeds Q^n. Reconstruct with `fast/post_gmp.py D out... --pbits 49` (needs gmpy2).
- One suffix table per prime answers all queries with the same `d` and `s`.
  List all the `(n, M)` pairs in one file to share the precomputation.
- `--out FILE` appends and skips primes already complete in the file, so a job cut off by a
  time limit, or a second GPU given the same range, continues where the first stopped. Disjoint
  `FIRST COUNT` ranges can run independently on several GPUs or nodes.
- `-DFP_RB=64` switches the scalar and CUDA builds to Montgomery R = 2^64 and
  62-bit primes (about 20% fewer primes). Use `--pbits 61` for these builds.

This example evaluates two table lengths for 256 items and a stash of size 12.

```sh
printf '256 307\n256 308\n' > queries.txt
./bin/cuckoo_fast_cpu 3 queries.txt 0 128 --stash 12 --out stash12.txt
python3 fast/post_gmp.py 3 stash12.txt --pbits 49 --stash 12
```

Use a separate output file for each choice of `D`, `s`, query list and prime width.
Both resume and postprocessing reject mismatched stash sizes. `post_gmp.py` infers `s`
from the residues unless specified. For `s > 0` it appends an `s` column and uses
`N_<n>_<M>_s<s>.txt` for `--dump`. Prime counts and reconstruction still use
`C(M,D)^n`.

Let `tmax` be the largest `n - s` in the batch, with `tmax < 2^20`. The two
packed triangles use `8 tmax^2` bytes per prime, about 2.1 GB at 16,384,
8.6 GB at 32,768 and 34 GB at 65,536. `--batch` sets how many primes are
processed together. The CUDA build defaults to what fits in free device memory.

## How the work is organized

- **Transform length** is `L = max(16, next_pow2(tmax))`. The convolutions
  use the kernel `1/k` only for `1 <= k < tmax`. No entry that is read picks
  up an unwanted wrapped term. When `L = tmax`, the last coefficient lands
  at index zero. See the comment on `transform_length`.
- **Tiles of columns**: step v writes column v of S and of V, which are stored by rows. The
  columns of eight consecutive steps are kept column-major in `SS` / `VS` and moved into the
  rows by `FlushTile`, so the writes into the 34 GB tables fill whole cache lines.
- **Convolution** (`convolve`): IFMA runs the top transform levels two per pass over the whole
  buffer, and for each block of 4096 entries the remaining forward levels, the pointwise product
  and the first inverse levels while the block is in L1. CUDA does the same with three kernels:
  top forward levels on tiles of 2048 entries in shared memory, a fused bottom-forward /
  product / bottom-inverse kernel on blocks of 2048, and top inverse levels.
- **Queries** (`QueryAll`, `k_query`): for every query out[q] = sum_w U[w] / (M - w) with
  U[w] = V[q][w] / (w! (q-w-1)!), which does not depend on (n, M). Each row of V is read once
  for all queries instead of once per query.

For a stash of size `s`, row `p` contains the suffix weights for `p+s` remaining
items divided by `C(p+s,s)`. The same transforms apply. The terminal term uses
the row factor `p!/(p+s)` and the column factor `s! C(v,d)^s/(v+s)!`.
When `s = 0`, these factors reuse the factorial and inverse factorial tables.
The final sum for each query uses `n-s` rows and restores the factor `C(n,s)`.

## What changed in the library (include/cuckoo)

- `Mint` stores residues in Montgomery form (R = 2^32): `Mint::set_mod(p)` replaces assigning
  `Mint::mod`, `val()` returns the residue, `Mint::one()` is 1.
- `Ntt::convolve` keeps the kernel spectrum in bit-reversed order with the 1/L factor folded
  in and caches the twiddle tables, so a convolution is one forward and one inverse pass.
- `build_one_table_suffix_ntt` uses transform length `max(2, next_pow2(tmax))`.
  The argument is in the comment above `one_table_ntt_length`.

## Checking the batch engine

`make check-fast` compares the scalar residues with the 32-bit program, including
nonzero stashes and resumed files. After building `bin/cuckoo_fail` and the desired
backend, `python3 fast/check.py bin/cuckoo_fast_gpu --post` also checks the GMP
reconstruction. Substitute `bin/cuckoo_fast_ifma` for the IFMA build. Pass
`--pbits 61` when checking a 62-bit build.

## Earlier checks without a stash

All against outputs of the previous version, byte for byte:

| build | n <= 512 (40 primes) | n = 1000 / 777 / 37 | n = 4096 (16 primes) | n <= 16384 (2 primes, 18 queries) | n = 65536, 2 primes x 6 / x 126 queries |
|---|---|---|---|---|---|
| host | yes | yes | yes | yes | — |
| IFMA (Xeon 8358) | yes | — | yes | — | yes / yes |
| CUDA (H100; also batches 1, 8, 40 on n <= 512) | yes | — | yes | — | yes / yes |

The IFMA build was tested before the CUDA-only kernels (`k_fwd_top`, `k_mid`, `k_inv_top`,
`k_query`) were added; those are inside `#ifdef __CUDACC__` and do not change the host code path.

- `make check`: 83 passed; `--algo ntt` equals `--algo cubic` at n = 32, 64, 128, 200.
- host build vs the 32-bit pipeline: N_bad(512, 634) reconstructed from 50-bit primes is
  identical to the value from 31-bit primes.

## Timings at n = 65536 (one prime, 126 queries)

| build | table | queries |
|---|---|---|
| CUDA, whole H100, batch 2, previous version | 6.5 s per prime | 2.2 s per prime |
| CUDA, whole H100, batch 2, this version | 3.5 s per prime | 0.75 s per prime |
| IFMA, Xeon 8358 core, this version | 104 s | 89 s |
