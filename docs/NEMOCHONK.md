# Mistral 5 Nano (NemoChonk)

**Status: experimental.** The `strata-poly` engine reads Mistral 5 Nano (NemoChonk 95B-A7B Preview, GGUF architecture
`nemochonk`) text and pictures. It has been checked on a tiny synthetic fixture and on real 53.4-59.1 GB AtomicChat and
Unsloth files on an RX 9070 XT 16 GB. Keep this page in step with what has actually been run.

## What the model is

NemoChonk is a hybrid model of 40 blocks. Each block starts with one of two mixers:

- **32 GDP layers**: a gated delta-product mixer with 24 heads, 128-value state, 3 Householder updates per token,
  a 4-tap causal convolution and output gating and norm.
- **8 attention layers**: 16 query heads, one key/value head, 256-value keys/values, no RoPE. An indexer scores
  token positions with 4 heads of 128 values and keeps the top 2,048 keys.

Hidden state is three residual streams joined by per-layer read/write/mix weights. Every block has a dense or expert
FFN, or no FFN: 28 MoE blocks, 4 dense blocks and 8 mixer-only blocks. The MoE blocks have 512 experts, top-10 plus
one shared expert, a 768-value latent, 4,096-value expert hidden size and squared-ReLU with a tanh clamp of 16.

Pictures use Mistral's Pixtral (patch-merge) vision encoder in the 3.4 GB BF16 mmproj: 30 blocks, width 2048,
16 heads of 128, patch 14, RMS norms, separate q/k/v/o projections, 2D RoPE (adjacent pairs; the first half of a head
turned by the row with even frequencies, the second by the column with odd frequencies), a SiLU-gated FFN, a final
RMS norm, a 2x2 patch merger (channel-major im2col), and a two-layer tanh-GELU projector to 3072. Each merged row
gets a `[IMG_BREAK]` row after it except the last. A prompt image is one `[IMG]` marker in the model's chat template:
the encoder's rows (merged patches and `[IMG_BREAK]` rows) stand in its place, followed by the text model's
`[IMG_END]` token.

The server handles the model's `[THINK]...[/THINK]` reasoning and `[TOOL_CALLS]name[ARGS]{json}` tool calls. The
`tekken-num3` pre-tokenizer splits numbers into right-aligned groups of three digits. Setup bundles the model's full
chat template because AtomicChat's GGUF carries a shorter template without tools.

## Install

```bash
./setup.sh --family nemochonk
```

`./setup.sh --family nemochonk` offers four pinned sizes:

- `MXFP4_MOE` (the default): AtomicChat's two shards (53.4 GB), MXFP4 routed experts and Q8_0 dense weights.
- `Q4_K_M`: AtomicChat's two shards (59.1 GB), Q4_K and Q6_K routed experts and Q4_K/Q6_K dense weights: larger than
  MXFP4_MOE, for testing and comparing the K-quant kernels.
- `UD-Q4_K_XL`: Unsloth's two shards (53.4 GB), the same MXFP4 experts and Q8_0 dense weights in a different
  repository.
- `UD-Q8_K_XL`: Unsloth's two shards (58.0 GB), the same MXFP4 experts with BF16 dense weights.

Setup writes `strata-nemochonk-<size>.json` and its start script. Other NemoChonk GGUFs can be run with
`--custom-gguf` or `--gguf-dir` when every tensor is a type the engine's kernels read (MXFP4, Q8_0, BF16, F32, F16 and
the K/IQ quantizations the quant layer and `gemm_iq_i8_grouped` cover); an unreadable type is refused at load with the
tensor named.

Images are on by default (`--vision yes`; `--vision no` turns them off): setup also downloads the 3.4 GB
`mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` and writes the CPU picture reader into the config. The Pixtral tower
runs on the CPU in this version (`vision_cpu_only`), so `--vision gpu` uses the CPU reader with a warning. On an
RX 9070 XT 16 GB the default is the CPU reader anyway; the encoder is elastic and stops after 120 s without a picture.
Setup offers 8K, 32K, 64K (the default), 128K and 200K contexts; `--max-context` overrides it. 64K takes about 0.8 GB
of attention-cache VRAM in fp16; 200K takes about 2.4 GB. A 256K context (`--max-context 262144`) has also been run on
the 16 GB card below.

On Linux with an AMD card, `strata-poly` is compiled with HIP. The engine's tiny fixture ran on an RX 9070 XT
(`gfx1201`) with ROCm.

## How it runs

- The 32 GDP layers, 8 sparse-attention layers, three-stream hyper-connections and latent shortcut MoE are native
  `strata-poly` code (`engine/src/poly/nemochonk*.{cpp,cu,hpp}`). Attention is sparse: the lightning indexer picks
  the top 2,048 keys per query.
- Routed experts live in the shared expert cache. Experts resident in VRAM run through `native_mmvq` /
  `native_mmvq_slots`; uncached experts run on the CPU with Strata's quant kernels (`cpu_experts`) for each layer's
  tensor type. On AVX-512 CPUs, `cpu_mxfp4_avx512.cpp` adds two-weight-row MXFP4 kernels with prepared Q8_0 activations
  for prompt batching. Dense layers use the engine's normal `lin` path for Q8_0, BF16, F32 and the quant types its
  kernels cover.
- During prompt prefill, the hot grouped GPU path calls `gemm_iq_i8_grouped` with each layer's expert type (MXFP4,
  Q4_K, Q6_K, Q8_0 and the other types its int8/WMMA kernel takes). Uncached experts used enough times are streamed
  through a 512 MiB device staging ring and reused across prompt calls, so the prompt path is not limited to
  one-token CPU expert calls. `STRATA_NEMO_STREAM=0` turns streaming off; `STRATA_NEMO_STAGE_MB` changes the ring size
  and `STRATA_NEMO_STREAM_MIN_USES` the reuse threshold; `STRATA_NEMO_PROMPT_GPU=0` keeps prompt experts on the CPU.
- A decode step batches the GDP and attention Q8_0 projections, fuses the GDP convolution, L2 norm, gate norm and
  squared-ReLU quantization, and fuses the MoE weighted sum, routed norm, latent projection and hyper-connection
  write. The shortcut MoE router and latent projection are queued before the mixer so CPU experts overlap with the
  card's mixer and shared expert.
- Decode tracks the recent routed uses of each expert and enables the engine's expert swaps (default 64 at a time,
  `--expert-swaps 0` keeps the split chosen at load). An uncached expert used often is uploaded into the slot of a
  cached expert used less, so the VRAM share rises during an answer instead of staying at the profile's initial
  placement. The prompt path fuses squared-ReLU clamp with its int8 activation quantization, and the GDP recurrence
  computes two value columns a warp with the decay and beta gates computed once a warp.
- Pictures: `tools/vision/own` reads the mmproj geometry (`vit_geometry.cpp`, projector `pixtral`), prepares the
  picture exactly as mtmd's dynamic-size preprocessor (bicubic with padding, 8 to 1,024 merged tokens), and runs the
  tower on the CPU (`vit_cpu.cpp`). The reader returns merged patch rows and `[IMG_BREAK]` rows as one SVE1 record;
  the server replaces each `[IMG]` in the prompt with that many pad rows followed by `[IMG_END]`, and the engine's
  ordinary `Image` row path feeds them to `strata-poly`. NemoChonk has no position table or RoPE on text positions, so
  picture rows are ordinary positions in the sequence.
- `STRATA_POLY_CPU_X2=0`, `STRATA_CPU_PROFILE=1`, `STRATA_NEMO_DECODE_STATS=1` and `STRATA_NEMO_PROFILE=1` (or `2`
  for host timings only) are profiling/debug switches used while tuning this path.

## Limits of this build

- The Pixtral vision tower runs on the CPU only in this version. `strata-vision --gpu` refuses its 128-value heads
  and the server falls back to the CPU reader; the model's encoder therefore takes seconds per picture rather than a
  fraction of a second. Setup marks the family `vision_cpu_only`.
- No MTP draft block, no snapshots and no repeated-text window (`--window 1`).
- One sequence and one card: `--batch`, `--layer-split` and `--draft-model` are refused.
- Quantized tensors must use a type the selected kernels cover. The engine runs the MXFP4_MOE, Q4_K_M, UD-Q4_K_XL and
  UD-Q8_K_XL files, and each layer's expert type is used by `native_mmvq`, `cpu_experts` and (for prompt batches)
  `gemm_iq_i8_grouped`; mixed per-layer types such as Me-Daniel's single-file DMix Q2_K (30.7 GB, IQ2_XS/IQ2_XXS/
  IQ3_XXS experts and Q6_K dense weights) work the same way. Other NemoChonk GGUFs can be run with `--custom-gguf` or
  `--gguf-dir` when every tensor is a type these kernels read; exotic lower-bit files whose expert types are missing
  are refused with the type named.
- `--kv` formats other than fp16 (the default) are not implemented.
- The AVX-512 MXFP4 CPU kernels are selected at runtime when the CPU has AVX-512 F/DQ/BW/VL + VNNI; other CPUs use
  the generic CPU expert path and have not been benchmarked.

## What has been tested

- A tiny synthetic NemoChonk GGUF (4 layers covering GDP dense, GDP MoE, attention MoE and mixer-only blocks, with
  `tekken-num3` metadata) matches a NumPy reference of the model graph to a correlation above 0.999. Prompt and
  one-token-at-a-time decode give the same logits; all experts in VRAM, none in VRAM and a mixed cached/CPU split
  agree bit for bit on the fixture.
- `poly_cpu_x4_test` checks the MXFP4 AVX-512 kernels bit for bit against the one-row kernel: 0 differing values of
  7,296 for odd block counts and precomputed scales, and 0 of 21,760 for both two-row prepared kernels across row
  counts 1..16. It and `poly_cpu_iq8_test` also check the eight-row IQ CPU kernels (Q3_K, Q4_K, IQ2_XXS, IQ2_XS,
  IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS) bit for bit against the one-row kernels: 0 differing values with
  `STRATA_POLY_CPU_IQ8` on or off, and 0 of 4,096 floats in the `cpu_experts(rows=8, m=1..8)` end-to-end check.
- The real 53.4 GB AtomicChat `MXFP4_MOE` file (two shards) ran on Linux on an RX 9070 XT 16 GB, Ryzen 9 9950X3D
  and 60 GiB RAM with ROCm, `--threads 16`, one server slot:
  - 16,530-token prompt: 14,072 ms (**1,174.6 tokens/s** prefill).
  - 94,665-token prompt: 101,822 ms (**929.7 tokens/s** prefill), 365 tokens generated in 6,751 ms (**54.1 tokens/s**
    decode) at 128K context.
  - 116,229-token prompt at 256K context (`--max-context 262144 --kv-whole`): 139,752 ms (**831.7 tokens/s**
    prefill), 327 tokens generated in 6,109 ms (**53.5 tokens/s** decode). The expert cache held 2,273 of 14,336
    routed experts (7.08 GiB) with 251 MiB of VRAM free after the prompt.
- Expert swaps: on the RX 9070 XT 16 GB with the 5.5 GiB expert cache and `--threads 16`, a 160-token answer went
  from 19.5% to 48.8% routed experts served from VRAM (1,947 swaps) and from **49.2** to **56.3 tokens/s**
  (+14%) with the same prompt and options. The prompt path (`4,582` tokens) stayed at about **1,280 tokens/s**
  (old 1,279-1,285, new 1,280-1,287; one outlier 1,158). `--prompt-batch 2048` raised the 4,582-token prompt to
  1,329-1,347 tokens/s but leaves fewer experts in VRAM, so the default stays 1,024.
- With `--expert-swaps 0` and a fixed 1,700-expert cache, greedy tokens match the previous engine binary on
  1,006-token prompts; expert swaps move some experts between the GPU and CPU sums, as in the other `strata-poly`
  engines, so `--expert-swaps 0` keeps the loaded split bit-identical. Short OpenAI chat requests with reasoning,
  streaming, a tool call and a tool-result round trip answered correctly.
- Quantizations (HIP, RX 9070 XT 16 GB, `--threads 16`, greedy): AtomicChat `MXFP4_MOE`, `Q4_K_M` and Unsloth
  `UD-Q4_K_XL`, `UD-Q8_K_XL` all answered a 28-token `What is 2+2? Answer with just the number.` prompt with `4` in a
  24-token cap. On the 2,185-token prompt (above the 2,048-token indexer window), `MXFP4_MOE`, `UD-Q8_K_XL` and
  Me-Daniel's DMix Q2_K also finished with `4`. `Q4_K_M` uses K-quant dense weights and routed experts; `UD-Q4_K_XL`
  uses MXFP4 experts with Q8_0 dense weights; `UD-Q8_K_XL` uses MXFP4 experts with BF16 dense weights; `DMix Q2_K`
  mixes IQ2_XS/IQ2_XXS/IQ3_XXS experts across layers with Q6_K dense weights. DMix answered `4` both with the normal
  HIP cache and grouped prompt path and with `--no-gpu-experts` (all experts on CPU, with `STRATA_POLY_CPU_IQ8` on
  and off).
- Vision preprocessing matches llama.cpp's mtmd bit for bit on `tiny_64x48.png` (112x84, 4x3 merged), `odd_333x333.png`
  (336x336, 12x12) and `shapes.png` (644x392, 23x14). The CPU tower's SVE1 output against mtmd's own encoding on the
  CPU: `tiny_64x48.png` (14 rows) global cosine 0.999980, smallest token cosine 0.999900; `odd_333x333.png` (155 rows)
  global cosine 0.997906, mean token cosine 0.997857. Most of the gap is the vision model's sensitivity to BF16
  rounding: llama.cpp computes each matrix product with BF16 activation rounding while this CPU tower uses F32
  activations by default (opt-in `STRATA_VIT_REF_ROUND=1` performs BF16 rounding; with it the global cosine is
  0.998247, token minimum 0.917030).
- An OpenAI chat request with `shapes.png` (640x400) to the live server on the RX 9070 XT with the CPU vision reader
  answered: "A red circle, blue square, and green triangle appear above the black text “STRATA 42” on a white
  background." (314 prompt tokens including the picture rows and `[IMG_END]`). Text requests continue to work after
  the picture.
- Server tests cover the template (including the `[IMG]` marker), the parser, the picture-row expansion with
  `[IMG_END]`, and the `tekken-num3` digit groups.
- Not yet run: Windows, macOS, multi-GPU, CUDA builds/runs, the Pixtral tower on a GPU, and contexts beyond 256K.
