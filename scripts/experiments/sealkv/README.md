# Qwen4 sparse KV experiments

These optional experiments use the Qwen4 IQR-V4 weights unchanged. The CPU oracle and AMD code
test the effect of subtracting a quantized block mean before coding the residual. The only
Trellis KV implementation here is an offline encoder. No HIP format uses Trellis for KV.

## Native cache

Build from the Radiance root with the same ROCm toolchain as your stock build. Use a separate
build directory. The only native target is gfx1201 with two ranks, one sequence, head dimension
256, one KV head per rank, eight query heads, and QSA with 512 pages of four tokens.
Use a fresh process per run, linear MTP0 or MTP3, no prefix cache, no KV streaming, no off-host
KV, and no prefix sharing. Other model families and batch sizes are outside this experiment.

```bash
cmake -S . -B build-seal -G Ninja -DRAD_WITH_HIP=ON -DRAD_GPU_TARGETS=gfx1201 \
  -DRAD_SEALKV_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-seal -j 16 --target radiance libr4d sealkv libref libgeneric libavx qwen4exp_fp8 spechub
export RADIANCE_HOME="$PWD/build-seal/radiance_home"
build-seal/bin/radiance --config scripts/experiments/sealkv/qwen4.yaml --check
build-seal/bin/radiance --config scripts/experiments/sealkv/qwen4.yaml
```

The example assumes that the intended devices have already been selected. Check the startup log for
`seal_store_d256` and `seal_attend_gate_wmma_d256_gqa8`. The supplied configuration uses a 40K window for
the first tests. Use a separate config for the long-window tests.

| kv-cache-dtype | Cold K/V | Row bytes | Four rows including metadata | Pool bytes/token/head |
|---|---|---:|---:|---:|
| i4r | rotated 4/4 | 260 | 1040 | 260 |
| seal-a | protected rotated 4/4 | 260 | 1044 | 261 |
| seal-b | centered rotated 4/4 | 260 | 1112 | 278 |
| seal-d | centered rotated 4/2 | 196 | 856 | 214 |

The native pool is an opaque U8 paged group with a declared byte width. The first four bytes of
each page hold the logical page number. A starts its rows immediately after the id. For B and D,
the next four bytes hold the BF16 K/V mean scales on the first
page of each group. The next 64 hold one quarter of the signed INT4 mean vector, biased by 8.
Pages 0 and 1 carry K, pages 2 and 3 carry V, in logical order. The four rows start at byte 72.
Each row ends in two FP16 scales. The device uses the physical block table for every quarter.
The portable oracle omits the per-page logical id and keeps the mean as a contiguous 272-byte
record. The native test checks agreement after undoing this layout change.

Each layer retains a BF16 sink of 128 tokens and a BF16 ring of T + 2,112 tokens. T defaults to
256. Set `RADIANCE_SEAL_TAIL=1024` for the longer quality experiment. Group [s, s+16) becomes
cold when s >= 128 and s+16 <= position+1-T. Visibility is checked independently for every row,
even when the same launch closes multiple groups. Rejected draft positions are overwritten.
A second view of just the live region holds the signed Walsh-Hadamard transform in FP16 for
WMMA. Total live bytes per layer are `2 * (T+2240) * 1024`. Closing a group always reads the
original BF16. Count both views in memory measurements. Batch sharing would require per-sequence
ownership and reclamation.

A wave handles all eight query heads of one selected table and one split. The cold-only path
avoids the per-lane branches needed for a mixed tile. K and V share one basis with the projected
live view, which allows a single online softmax, FP16 normalized partials, and one inverse
transform in the stock split reducer. The scalar oracle applies raw Q to BF16 live K and
accumulates the live and rotated contributions separately. Expect FP rounding differences.
The plugin reserves 32.25 MiB of shared scratch. No full-history expanded cache is created.

### Optional experiments

Set a variable to 1 to enable the corresponding experiment. Unset it to disable it. Start a
fresh process for each change. The plugin is opt-in and the received cache never changes format
during a session. Check the startup bindings and keep the launch environment with the results.

| Variable | Effect |
|---|---|
| `RADIANCE_SEAL_READER=scalar` | Select the first-generation oracle. The default is `wmma`. |
| `RADIANCE_SEAL_SEPARATE_GATE` | Run sigmoid and activation quantization after the plain merge. |
| `RADIANCE_SEAL_PAIR` | Interleave Q dimensions once, decode low and high code pairs, undo the V permutation in LDS. |
| `RADIANCE_SEAL_MEAN_PLANE` | Pack complete-group means in a logical plane inside the existing B1 allocation. |
| `RADIANCE_SEAL_LDS_MEAN` | Decode the means once per four-row page into LDS. |
| `RADIANCE_SEAL_MEAN_SPLIT` | Apply K means before softmax, then weight V means by the visible probability mass per page. |
| `RADIANCE_SEAL_GROUP_PAGES` | Sort full pages in groups of 32, preserving any partial last page. |
| `RADIANCE_SEAL_SPLITS` | Force 1–64 splits when the requested layout fits scratch. Meant for fixed shapes. |
| `RADIANCE_SEAL_SHORT_ONCE` | Share the exact short-prefix selection across layers while retaining per-query lengths. |

The two shared-mean modes are mutually exclusive. The paired decoder uses the original striped
layout and direct means. The ordinary i4r path is unchanged when the experimental flags are off.

## Independent tests

Build the CPU oracle with a C++17 compiler. Python requires NumPy. HIP tests additionally
require ROCm PyTorch, with the test device selected explicitly. Use a scratch folder outside
the source tree for run data.

```bash
export SEAL_NATIVE="$PWD/build-seal/radiance_home/kernels/sealkv.so"
cd scripts/experiments/sealkv
export OUT="$(mktemp -d)"
export SEAL_REFERENCE="$OUT/reference.so" SEAL_HIP="$OUT/shadow.so"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
g++ -O3 -march=native -ffp-contract=off -shared -fPIC -fopenmp -I../../../abi \
  reference.cpp trellis.cpp -o "$SEAL_REFERENCE"
python3 replay.py "$OUT/p0"
hipcc --offload-arch=gfx1201 -std=c++17 -fno-fast-math -ffp-contract=off -O3 \
  -I../../../libr4d -I../../../abi -fPIC -shared shadow.hip sparse.hip -o "$SEAL_HIP"
python3 hipcheck.py
python3 native_test.py
python3 sparse_test.py --out "$OUT/sparse.csv"
python3 microbench.py "$OUT/micro.csv"
python3 config_test.py ../../../build-seal/bin/radiance
```

Run `cptc.py` with PyTorch and the unmodified
[SealKV source at b14f5c5a](https://github.com/Dao-AILab/sealkv-kv-quant-inference/tree/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1)
on PYTHONPATH. It tests both 128-dimensional rings against the supplied reference, including
scale rounding, bit ordering, tail biting and zero vectors. The supplied Gaussian codebook is
loaded from that checkout. No external CUDA kernels or third-party source files are vendored.

## Trace and accuracy build

Use a second build with `-DRAD_SEALKV_LAB=ON` in place of `-DRAD_SEALKV_NATIVE=ON`. Omit the
`sealkv` plugin target. Set `profile-ops: true`, `kv-cache-dtype: bf16` and
`RADIANCE_DEBUG_QSA_EAGER=1`. To capture, create an output directory, set
`RADIANCE_SEAL_CAPTURE` to its path, then send an uncached B1 request. Profiles force immediate
execution so the tap runs at the attention call. Treat the resulting activations as private
input data. Use synthetic prompts only. Capture writes each rank's selected logical page ids,
complete groups, query, positions and live tail. Unseen padding is excluded. Layer numbers are
ordinals in order of first observed KV allocation on that rank.

```bash
python3 traces.py "$OUT/capture" --out "$OUT/real.csv"
python3 traces.py "$OUT/capture" --pattern 'r0-l00-n8192-*.kvq' --trellis --out "$OUT/cptc.csv"
python3 sparse_test.py --dir "$OUT/capture" --out "$OUT/sparse-real.csv"
```

For model-in-loop experiments, unset capture, use MTP0 and set `RADIANCE_SEAL_VIEW=R` for
the BF16 reference and the stock formats. Set the variable to A, B, C, D or E with BF16 KV
for a simulated candidate. Appending 0 disables sink/tail protection. Set
`RADIANCE_AQL_CHAIN=0` throughout this comparison. The diagnostic view rebuilds the prefix in
scratch and routes each query separately. Its speed and memory are unsuitable for benchmarking.
Use `kld-record`, `kld-corpus` and `kld-top: 0` for the reference, then `kld-ref` and `kld-out`
on each candidate. Set score_from to length minus 257 to score the final 256 tokens. The
summarizer accepts `quality-<name>-0/scores.json` and its binary .rows file, checks the reference
form and reports the distribution gate. It can also read the workspace runner's
`bench-<name>-<depth>/samples.json` files.

## Interpreting the results

The microbenchmark times single-layer reads on fixed B1 synthetic page tables, after QSA
selection. Each query has its own selected pages, including a partial final page. A is the
stock i4r decode operator with one query per selected table, including in the 2,048-query
test. B and D use the plugin's plain reader. Writes include the BF16 append and all eligible
groups closing at that step. Timings are the median of 15 graph replays of 10 calls. KV values
repeat every 2,048 positions. This is a hot-cache measurement. Only the last query of each
microbenchmark shape is compared with an explicit reconstruction. The independent native
test checks causality, changed future tokens, reuse with unrelated KV, rollback, and fused
GQ/GHQ codes and scales.

For MTP3 diagnostics, set `RADIANCE_SEAL_DRAFT=1` on the native build with a fixed draft
window and greedy sampling. This records private token IDs on stderr for all MTP3 requests.
Use one sequence per request and a fresh server for each format. Save a server.log and
one file per request named `<sample>.sse.jsonl`, in request order. Each line should contain
the decoded streaming response as the value of an `event` field, including choice token IDs.
Run `python3 drafts.py BF16_DIR CANDIDATE_DIR comparison.json` on two runs of the same
prompts. Preserve file modification times. Only identical verified prefixes with at least three
continuation tokens count. This offline prefix comparison estimates greedy acceptance. It
does not measure the runtime of an engine verifying a substituted proposal.

To reconcile the workspace runs, use `python3 report.py OUT QUALITY_DIR BENCH_DIR NATIVE_DIR`.
The script compares scores to quality-i4r-0 using 5,000 prompt resamples stratified by source.
For timing runs it checks the prompt hashes, finish reason, preemptions, loaded rows, memory
layout and resource audit. Keep measurements on different pairs of devices separate. For
paired captures, pass a directory containing overlap-R-0 and overlap-B-0 or overlap-D-0.
Only prefill queries with matching length and prompt hashes enter the page overlap table.

The optional trellis replay emits mean computation, normalization, Viterbi and packing times
separately. F uses one scale per head and Fsplit uses one per half head. Dnorm and Dnormsplit
quantize the same normalized FP16 vectors with the scalar codec and restore their BF16
scales. These normalization controls are offline probes. Their extra scales and half-head
duplication are excluded from the native layout. D's ordinary CPU timing packs all complete
groups. Compare the Viterbi time to the matched Dnorm control for the same selected rows.

### Replay a diagnostic capture

In the separate lab build set `RADIANCE_SEAL_CAPTURE` to a writable directory,
`RADIANCE_SEAL_BATCH_TRACE=1` and `RADIANCE_DEBUG_QSA_EAGER=1`. Capture an uncached BF16
TP2 request on the full 1M window. QBT1 contains the step's positions, sparse selection,
physical table, BF16 queries and only the touched groups. It skips repeated padding in draft
steps. Plain, GHQ and GQ modes use p, h and g. The gate input in isolated replays is seeded;
end-to-end runs use the model's own gate and projection.

```bash
python3 trace_stats.py "$CAPTURE" "$OUT/trace.csv"
python3 batch_replay.py "$CAPTURE" "$OUT/real.csv" --pattern 'r0-l05-n131072-t2048.qbt' \
  'r0-l05-n1046528-t2048.qbt' --kinds abd --compare --modes phg
python3 rotation_test.py "$CAPTURE" "$OUT/rotation.csv"
python3 precision_test.py "$OUT/precision.csv"
python3 calibrate.py "$CAPTURE" "$OUT/calibration.csv"
```

Use `--sweep` for per-shape splits and `--full-step` for full captured queries only.
`native_report.py` consumes the archived workspace runner layout. Keep baseline and candidate
servers on the same pair with the same prompt hash and generated length. Single-prompt screens
cannot establish release parity.
