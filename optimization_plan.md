# Int8 Quant/Dequant Kernel Optimization Plan

Analysis of the two CUDA kernels used in the `Linear8bitLt` (LLM.int8()) GEMM path:

- **Quantize:** `kInt8VectorQuant` — `csrc/kernels.cu:1333`
  (launched from `csrc/ops.cu:428-430` as `<<<rows, 1024>>>`)
- **Dequantize:** `kdequant_mm_int32_fp16` — `csrc/kernels.cu:1397`
  (launched from `csrc/ops.cu:410-420` with `threads=512`, `num_per_thread=4`)

Both kernels are memory-bandwidth bound, so load/store width and redundant
traffic dominate performance — not the arithmetic.

## Do they use 128-bit loads by default?

**No, not by default — only one of the two kernels vectorizes, and only for one operand.**

| Kernel | Load width |
|---|---|
| `kInt8VectorQuant` (quantize) | **Scalar 16-bit** `half` loads via `__ldcs` — *not* vectorized |
| `kdequant_mm_int32_fp16` (dequant) | **128-bit** for the int32 input (`cub::BlockLoad<int, …, BLOCK_LOAD_VECTORIZE>`, 4 items/thread = 4×int32 = 128 bit) ✓ — but stats loads and the fp16 output store are scalar |

## Inefficiencies in `kInt8VectorQuant` (quantize)

1. **Scalar 16-bit loads.** `const T absval = __ldcs(&row_data[i])` reads one
   `half` (2 bytes) per thread. A warp reads only 64 bytes/iteration. It could
   load `float4`/`int4` (8 halfs = 128 bit per thread) to cut instruction count
   and better saturate bandwidth. This is a memory-bound kernel, so this matters.

2. **Reads the input twice.** The first loop computes the row absmax; the second
   loop re-reads `row_data[i]` to quantize. That is ~2× the fp16 read traffic.
   Worse, it uses `__ldcs` (streaming / evict-first hint), which *deprioritizes*
   caching — so the second pass is likely to miss L2 and hit DRAM again. For
   fixed tile sizes you'd cache values in registers/shared memory instead.

3. **Fixed 1024 threads/block regardless of `cols`** (`<<<rows, 1024>>>`). For
   narrow rows (`cols < 1024`) most threads are idle in the reduction; for wide
   rows each thread grid-strides. No adaptation to shape.

4. **Branchy sparse-decomp reduction:**
   `fmaxf(x, absval < threshold ? absval : x)` in the hot loop (minor).

## Inefficiencies in `kdequant_mm_int32_fp16` (dequant)

1. **Scalar fp16 output stores.** Each thread writes 4 contiguous halfs as 4
   separate `out[outIdx] = …` scalar stores (8 bytes/thread), not a vectorized
   `half4`/`int2` store. Coalesced but sub-optimal store width.

2. **Integer div/mod per element.** `row_idx = idx / numCols; col_idx = idx % numCols`
   done `ITEMS_PER_THREAD` (4) times per thread. Integer div/mod is expensive;
   could be strength-reduced or derived incrementally.

3. **Redundant `rowStats` reloads** via scalar `__ldg` — the same `row_idx`
   repeats across a run of columns, but it's re-fetched per element (L2 usually
   absorbs this, so minor).

## Net assessment

- The **dequant kernel is reasonably optimized** on the input side (128-bit
  vectorized int32 loads via CUB), with a smaller opportunity in vectorizing the
  fp16 stores and cheapening the index math.
- The **quantize kernel is the bigger opportunity**: scalar 16-bit loads +
  double read of the input are the two main inefficiencies. Vectorizing loads
  (e.g. `float4`) and computing absmax + quantizing from register-cached values
  in a single pass (or using `__ldg` so the second pass hits L2) would
  meaningfully improve throughput.

## Proposed optimizations (priority order)

1. **[High] `kInt8VectorQuant`: vectorized single-pass load.** Load fp16 with
   128-bit vector loads (`float4` / 8 halfs per access), keep the values in
   registers, compute the block absmax, then quantize from registers — removing
   the second global read entirely.
2. **[Medium] `kInt8VectorQuant`: shape-aware launch.** Choose block size based
   on `cols` instead of a hard-coded 1024 threads.
3. **[Medium] `kdequant_mm_int32_fp16`: vectorized fp16 stores.** Emit a single
   `half4`/`int2` store per 4 elements instead of 4 scalar stores.
4. **[Low] `kdequant_mm_int32_fp16`: cheaper index math.** Strength-reduce the
   per-element `div`/`mod` by `numCols`.

## Next steps

- Prototype the vectorized single-pass `kInt8VectorQuant` and benchmark against
  the current implementation across representative shapes.
- Validate numerical parity (bit-exact quantization output) via the existing
  int8 tests before/after.

---

# 4-bit (NF4/FP4) Quant/Dequant Kernel Analysis

Kernels used in the `Linear4bit` path:

- **Quantize (blockwise):** `kQuantizeBlockwise` — `csrc/kernels.cu:271`
  (small-block variant `kQuantizeBlockwiseSmall` at `:388`)
- **Dequantize (standalone):** `kDequantizeBlockwise` — `csrc/kernels.cu:467`
- **Fused 4-bit GEMM:** `kgemm_4bit_inference_naive` — `csrc/kernels.cu:1453`
  (backs the `gemm_4bit` / `gemv_4bit` ops)

## Does quant/dequant happen inside the GEMM kernel?

- **Quantization: No.** `kQuantizeBlockwise` runs **once, ahead of time** — when
  the weight is packed into `Linear4bit` (at `.to(device)` / model load). It is
  never part of the forward GEMM.
- **Dequantization: depends on the path.**
  - **Fused inference path** (`kgemm_4bit_inference_naive`, backing
    `gemm_4bit` / `gemv_4bit`): **dequant is fused into the GEMM.** Lines
    1519-1526 load the packed 4-bit B and look up `quant_map[...] * local_absmax`
    to dequantize **on-the-fly into registers** (`local_B`), then immediately
    multiply-accumulate with A. The dequantized weight is **never written to
    global memory** — it lives only in registers. This is the whole point:
    4-bit weights save DRAM bandwidth, and dequant cost is hidden behind the
    matmul.
  - **Fallback / training-grad path** (`_dequant_linear_fallback`, explicit
    `dequantize_4bit()`): dequant is a **separate kernel**
    (`kDequantizeBlockwise`) that materializes the full fp16/bf16 weight to
    global memory, followed by a standard cuBLAS `linear`. Used when the fused
    kernel does not apply (e.g. gradients needed, unsupported shapes).

## Inefficiencies in `kQuantizeBlockwise` (quantize) — one-time, low priority

1. **Single-pass, register-cached** (loads into `vals`, block-reduces absmax,
   quantizes from registers) — no double global read. **Good.**
2. Uses CUB `BLOCK_LOAD_WARP_TRANSPOSE` — coalesced but **not explicit 128-bit**
   vector loads.
3. **Branchy NF4/FP4 encode** (`dQuantizeNF4` / `dQuantizeFP4` are if/else search
   trees) → warp divergence. Minor since it runs once.
4. `1.0f / local_abs_max` with no guard → an all-zero block yields `inf`→NaN
   (edge case).
5. `__syncthreads()` on every grid-stride iteration (usually 1 iter, so minor).

## Inefficiencies in `kDequantizeBlockwise` (standalone dequant) — the real opportunity

1. **Byte-granular packed loads.** `BLOCK_LOAD_WARP_TRANSPOSE` on `unsigned char`,
   `NUM_PER_TH` bytes/thread — **not 128-bit**. Contrast with the GEMM kernel,
   which uses `reinterpret_cast<int4*>` (16 bytes = 32 nibbles/thread). This
   kernel could do the same for much better bandwidth.
2. **Branchy tree dequant.** Uses `dDequantizeNF4` / `dDequantizeFP4Tree`
   (comparison trees) instead of a **16-entry shared-memory LUT** like the GEMM
   kernel's `quant_map[16]`. The LUT avoids divergence — an easy, consistent win.
3. **Redundant absmax loads.** Every thread in a quant block `__ldg`s the *same*
   absmax value (line 498). Could broadcast via shared memory / shuffle (L2
   absorbs most of it, so minor).

## Inefficiencies in `kgemm_4bit_inference_naive` (fused GEMM) — literally named "naive"

1. **It is a GEMV, not a tiled GEMM.** One warp computes one output row; `local_C`
   is warp-reduced to a single scalar. **No shared-memory tiling and no reuse of
   B across multiple A rows** → for batch `M>1` it re-streams weights and gives
   up data reuse. This is why a separate hand-tuned path
   (`_gemm_4bit_use_custom_cuda` / ROCm) exists for some shapes.
2. **A is reloaded per warp** (no shared-memory staging of the activation vector)
   → redundant A traffic across the block.
3. **Good parts:** 128-bit `int4` vectorized loads for both A and B, and the
   16-entry `quant_map` LUT for branch-free dequant.

## Net assessment (4-bit)

- Quant is a one-time, already-decent kernel — **low priority**.
- The **standalone dequant kernel** is the clear win: switch to `int4`
  vectorized packed loads + a shared-memory 16-entry LUT (both already proven in
  the GEMM kernel).
- The **fused GEMM** is bandwidth-optimal for the GEMV (`M=1`) case but naive for
  larger batches — tiling / A-staging would help `M>1`.

## Proposed optimizations (4-bit, priority order)

1. **[High] `kDequantizeBlockwise`: 128-bit packed loads.** Load the packed
   4-bit bytes via `int4` (16 bytes/thread) instead of byte-granular CUB loads.
2. **[High] `kDequantizeBlockwise`: shared-memory 16-entry LUT.** Replace the
   `dDequantizeNF4` / `dDequantizeFP4Tree` comparison trees with a `quant_map[16]`
   LUT (mirroring `kgemm_4bit_inference_naive`) to remove branch divergence.
3. **[Medium] `kgemm_4bit_inference_naive`: tiling for `M>1`.** Stage A in shared
   memory and reuse B across output rows to recover data reuse for batched
   inference.
4. **[Low] `kDequantizeBlockwise`: broadcast absmax** across a quant block via
   shared memory / shuffle instead of per-thread `__ldg`.
5. **[Low] `kQuantizeBlockwise`: guard against zero-absmax blocks** to avoid
   `inf`/NaN.

---

# 4-bit GEMM Backends and the Forward / Backward Split

## Three forward GEMM backends (dispatched in `csrc/gemm_4bit.cu`)

The `gemm_4bit<T>` C entry point computes `out[M,N] = A[M,K] @ B[N,K]^T + bias`
(B = packed NF4/FP4 weights) and selects a backend per-call by GPU architecture
and problem shape:

- **SIMT** (`gemm_4bit_simt.cu`): portable CUDA-core path. Always used for
  `fp32` or small `M` (`M<=3`), and as the fallback whenever the MMA tiles would
  underutilize the GPU or when `K % 64 != 0` (an MMA requirement).
- **SM75 MMA** (`gemm_4bit_sm75.cuh`): Turing tensor cores, `m16n8k8`,
  **fp16 only** (bf16 has no sm75 tensor-core support → falls back to SIMT).
- **SM80+ MMA** (`gemm_4bit_sm80.cu`): Ampere/Hopper/Blackwell tensor cores,
  `mma.sync.aligned.m16n8k16.row.col.f32.{bf16,f16}...` with fp32 accumulation.
  Real tiled GEMM: 128x128 output tiles, 8 warps/CTA, K-chunked, A/B staged in
  shared memory (padded strides to limit bank conflicts), `ldmatrix` fragment
  loads. Dequant is fused: packed 4-bit B is unpacked and scaled by `absmax`
  on-the-fly before feeding the tensor cores; weights never materialize to
  global memory. Handles nested/double-quantized absmax.

`kgemm_4bit_inference_naive` (`csrc/kernels.cu:1453`) is the older GEMV-style
kernel; the SIMT/MMA backends above are the modern, tiled replacements that fix
its lack of tiling/reuse for `M>1`.

### Purpose of `gemm_4bit_sm80.cu`

The high-throughput **forward** 4-bit matmul for SM80+. It is the big-batch
tensor-core counterpart to the naive GEMV kernel, chosen by the dispatcher when
`M` is large enough (e.g. prefill / batched inference / training forward) to
benefit from tensor cores.

## Forward vs. backward — this is the key axis (not "inference vs. training")

The 4-bit fused GEMM kernels compute **only the forward** `out = A @ B^T`. The
forward pass is shared by inference and training, so:

- **Inference:** uses the fused dequant + (SIMT/MMA) GEMM.
- **Training (QLoRA):** also uses it, but **only in the forward pass**. Training
  forward has large `M` (batch x seq), so the dispatcher picks the SM80 MMA path.

Therefore the kernel is **forward-only / weight-frozen**, not inference-exclusive.

### Backward pass (`autograd/_functions.py`, `MatMul4Bit.backward`, lines 364-386)

- **`grad_B` (weight gradient): not computed.** The 4-bit weights are **frozen**
  (QLoRA trains separate fp16 LoRA adapters, not the quantized base weights).
- **`grad_A` (activation gradient):** computed as
  `torch.matmul(grad_output, F.dequantize_4bit(B).to(...))` — a **full standalone
  dequantize + plain (cuBLAS) matmul**, NOT the fused tensor-core kernel.

### Why there is no fused dequant+matmul kernel for the backward

It comes down to the **contraction axis** vs. the packed layout:

- Forward `out = A[M,K] @ B[N,K]^T` contracts over **K**; blockwise absmax runs
  **along K**, so the fused kernel streams contiguous K-blocks of B, each one
  quantization block with a single absmax — coalesced unpack, cheap on-the-fly
  dequant.
- Backward `grad_A = grad_output[M,N] @ B[N,K]` contracts over **N**, i.e. needs
  `B^T`. Walking B along N for a fixed K means:
  1. **Transposed, non-coalesced access** into a K-packed `uint8` buffer, with
     cross-byte nibble extraction.
  2. **Scattered absmax** — gathered elements belong to different quantization
     blocks with different scales, losing the "one scale per contiguous chunk"
     property.
  3. **Hard MMA fragment loading** — producing a transposed *dequantized*
     quantized operand for `ldmatrix`/MMA is a genuinely different, much more
     complex kernel (transposed variants across SIMT/sm75/sm80).

Given weights are frozen (no `grad_B` at all), the payoff of a fused transposed
backward is low. The chosen path — dequantize B once (coalesced, along its
natural K-blocked layout) into fp16, then a battle-tested cuBLAS GEMM that
handles the transpose for free — is simpler, numerically safe, and adequate
since backward is less latency-critical than the token-by-token forward.

### Which dequant kernel the backward path uses

`F.dequantize_4bit(B)` in the backward resolves to the standalone blockwise
dequant kernel:

```
F.dequantize_4bit(B, quant_state)
  -> torch.ops.bitsandbytes.dequantize_4bit
    -> backends/cuda/ops.py: _dequantize_4bit_impl            (ops.py:454)
      -> lib.cdequantize_blockwise_{bf16,fp16,fp32}_{nf4,fp4} (ops.py:466-478)
        -> csrc/kernels.cu: kDequantizeBlockwise              (kernels.cu:467)
```

The specific entry point is chosen by (output dtype x quant_type), e.g.
`cdequantize_blockwise_bf16_nf4`. For nested (double-quantized) states, the
compressed absmax is dequantized first (`dequantize_blockwise` -> same
`kDequantizeBlockwise` template with `General8bit`), then the 4-bit weight.

### Why this raises the priority of the `kDequantizeBlockwise` optimizations

`kDequantizeBlockwise` is **not** a niche fallback — it runs on **every QLoRA
training backward step** (`grad_A`) and every explicit `dequantize_4bit()` call,
materializing the full fp16/bf16 weight to global memory. The two inefficiencies
flagged above (byte-granular loads instead of `int4`, and branchy tree dequant
instead of a shared-memory 16-entry LUT) therefore directly tax training
throughput, making this the highest-value 4-bit optimization target.
