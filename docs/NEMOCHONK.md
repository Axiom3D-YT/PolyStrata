# Mistral 5 Nano (NemoChonk)

**Status: experimental.** The `strata-poly` engine has an implementation for text-only Mistral 5 Nano (NemoChonk
95B-A7B Preview, GGUF architecture `nemochonk`) and reads the `MXFP4_MOE` files. It has been checked on a tiny
synthetic fixture and on the real 53.4 GB AtomicChat file on an RX 9070 XT 16 GB. Keep this page in step with what
has actually been run.

## What the model is

NemoChonk is a hybrid model of 40 blocks. Each block starts with one of two mixers:

- **32 GDP layers**: a gated delta-product mixer with 24 heads, 128-value state, 3 Householder updates per token,
  a 4-tap causal convolution and output gating and norm.
- **8 attention layers**: 16 query heads, one key/value head, 256-value keys/values, no RoPE. An indexer scores
  token positions with 4 heads of 128 values and keeps the top 2,048 keys.

Hidden state is three residual streams joined by per-layer read/write/mix weights. Every block has a dense or expert
FFN, or no FFN: 28 MoE blocks, 4 dense blocks and 8 mixer-only blocks. The MoE blocks have 512 experts, top-10 plus
one shared expert, a 768-value latent, 4,096-value expert hidden size and squared-ReLU with a tanh clamp of 16.

The server handles the model's `[THINK]...[/THINK]` reasoning and `[TOOL_CALLS]name[ARGS]{json}` tool calls. The
`tekken-num3` pre-tokenizer splits numbers into right-aligned groups of three digits. Setup bundles the model's full
chat template because AtomicChat's GGUF carries a shorter template without tools.

## Install

```bash
./setup.sh --family nemochonk
```

`./setup.sh --family nemochonk --model MXFP4_MOE` downloads AtomicChat's two MXFP4_MOE shards (53.4 GB), prepares the
tokenizer and writes `strata-nemochonk-mxfp4_moe.json` and its start script. Only that quantization is supported for
now. Setup offers 8K, 32K, 64K (the default), 128K and 200K contexts; `--context` overrides it. 64K takes about
0.8 GB of attention-cache VRAM in fp16; 200K takes about 2.4 GB.

On Linux with an AMD card, `strata-poly` is compiled with HIP. The engine's tiny fixture ran on an RX 9070 XT
(`gfx1201`) with ROCm.

## Limits of this build

- Text only. No image tower, no MTP draft block, no snapshots and no repeated-text window (`--window 1`).
- One sequence and one card: `--batch`, `--layer-split` and `--draft-model` are refused.
- Only `MXFP4_MOE` experts and the current dense tensor types are checked. Other NemoChonk quantizations are refused.
- Experts in VRAM use the GPU MXFP4 kernel (`native_mmvq`); experts outside VRAM use the CPU MXFP4 dot path.
  Prompts are read one token's experts at a time, so long prompts are expected to be slow until a batched path is
  added.
- `--kv` formats other than fp16 (the default) are not implemented.

## What has been tested

- A tiny synthetic NemoChonk GGUF (4 layers covering GDP dense, GDP MoE, attention MoE and mixer-only blocks, with
  `tekken-num3` metadata) matches a NumPy reference of the model graph to a correlation above 0.999.
- Prompt and one-token-at-a-time decode give the same logits; all experts in VRAM, none in VRAM and a mixed
  cached/CPU split agree bit for bit on the fixture.
- The real 53.4 GB AtomicChat file (two `MXFP4_MOE` shards) ran on Linux on an RX 9070 XT 16 GB, Ryzen 9 9950X3D
  and 60 GiB RAM with ROCm 7.10.0a20251120: it loaded in 2.5-4.8 s, with 2,981 of 14,336 routed experts in VRAM
  (9.3 GiB) at 64K context and 2,469 (7.7 GiB) at 200K. Short OpenAI chat requests with reasoning, streaming, a tool
  call and a tool-result round trip answered correctly. After the first prompt warmed the file cache, a 90-token
  prompt was read in 2.79 s (32.2 tokens/s) and 39 tokens generated in 1.71 s (22.8 tokens/s); a 96-token
  tool-result prompt read in 1.58 s (60.8 tokens/s) and generated 48 tokens at 23.0 tokens/s. The first prompt of a
  start (22 tokens) took 6.69 s to read and generated 25 tokens at 11.3 tokens/s.
- Server tests cover the template, the parser and the `tekken-num3` digit groups.
- Not yet run: prompts long enough to exercise most of 64K or 200K context, Windows, macOS, multi-GPU and CUDA.
