# hipfire gfx1100 spec-verify kernels -> Avalon (design + stub)

Status: #998 (draft vocab subset) IMPLEMENTED, syntax-checked only (g++ -fsyntax-only on
llama-model.cpp and models/qwen35.cpp), never built, never run on a 7900 XTX.
#987 and #989 remain design only. Everything is off by default and changes no behaviour.

## #998 implementation (qwen35 dense MTP only)
- Enable: `LLAMA_MTP_VOCAB_SUBSET=65536` (K rows). Optional `LLAMA_MTP_VOCAB_SUBSET_FILE`: one token id per
  line (frequency order from calibration text). Without a file: all control/byte/user-defined/EOG ids, then
  the lowest ids (BPE merge order, a rough frequency proxy, NOT hipfire's calibrated list).
- Load (`llama_model_build_mtp_vocab_subset`, llama-model.cpp): copies K raw lm_head rows (any quant type) into
  `model.mtp_head_sub` on the head's buffer type, ids in `mtp_head_sub_ids`. Skipped if the head has a scale
  tensor, sits in a repacked buffer, or sizes do not match.
- Graph (`graph_mtp`, models/qwen35.cpp): mul_mat over the subset, ggml_set_rows into a -1e30 filled
  full-vocab logits tensor. Samplers and the verify step see unchanged shapes; verify keeps the full head.
- Not done: tokenizer-hash guard, qwen35moe MTP, calibrated id list. Risk: draft acceptance (tau) can drop;
  the scatter adds two n_vocab x n_out copies. Test plan below still applies.

Upstream pin: Kaden-Schutt/hipfire tag v0.4.8 (commit b5fd621d, 2026-11-25).
Licence: hipfire is dual MIT / Apache-2.0. Files copied or ported must keep
their SPDX header and the copyright line of the author (see NOTICE.md here).
This is a fork-only branch. Nothing is proposed upstream to either project.

## What upstream measured (hipfire README, 7900 XTX, qwen3.8-27b.mq4-xts, MTP)

| PR | Change | Reported gain |
|----|--------|---------------|
| #987 | int8-activation GEMV for 2..5-row verify | 1.14-1.23x decode |
| #989 | WMMA split-K verify attention (Q8_0 KV) | 1.24-1.27x at 32K, 1K neutral (stacked) |
| #998 | MTP draft over a 65,536-token vocab subset | further 1.07-1.09x |

All three are verify/draft-step only, numeric not byte-identical, and measured
on hipfire's own formats and model (27B dense). They do not transfer as numbers.

## Mapping, from reading both trees

### #987 int8 verify GEMV  -> mostly already in Avalon
- hipfire: `kernels/src/gemv_mq4g256v2_q8x.hip` (Ben1078). Quantizes the
  activations to int8 with one f32 scale per 32 values, then `v_dot4_i32_iu8`
  against MQ4 nibble codes, reading each weight row once for all B rows.
- Avalon: `ggml/src/ggml-cuda/mmvq.cu` already is this design. Activations go
  to `block_q8_1`, `vec_dot_*_q8_1` uses dp4a, `ncols_dst` up to the batch
  limit shares one weight read. RDNA3 has its own parameter table
  (`MMVQ_PARAMETERS_RDNA3_0`) and a comment already tuning Q8_0 for 2-4 column
  MTP verification (4 warps).
- Gap: that RDNA3 table returns 1 warp for every type other than Q8_0 when
  `ncols_dst > 1`. So the only candidate is retuning rows-per-block / warps
  for the 4-bit GGUF types used on the 7900 XTX (Q4_0, Q4_K, IQ4_XS, IQ4_NL)
  at ncols 2..5. That is a parameter sweep, not a kernel port. hipfire's
  MQ4 layout (FWHT-rotated activations, 256-groups) has no GGUF equivalent,
  so the kernel itself is not portable.
- Expected value: small, unknown until swept. Needs a 7900 XTX.

### #989 WMMA split-K verify attention -> narrow port, real candidate
- hipfire: `kernels/src/attention_verify_wmma.gfx1100.hip` (601 lines,
  Ben1078, Apache-2.0). Hard-wired to 24 q heads / 4 kv heads / head_dim 256,
  1..8 verify rows, plain Q8_0 KV. One block per (kv head, key span), f16
  WMMA operands with f32 accumulation, lazy softmax rescale, partials merged
  by a reduce kernel.
- Avalon: `fattn.cu` routes RDNA3 (`amd_wmma_available`) to the MMA f16
  kernels (`fattn-mma-f16.cuh`), including a Q8 KV and sparse (QSA) path.
  `ncols1` is chosen from 1/8/16 per `ncols2`, so a 4-row verify batch is
  padded to a wider tile. hipfire's own note says the f16 WMMA tiers waste
  12 of 16 columns at 4 rows, which is the same pattern.
- Port shape: add an opt-in branch in the RDNA3 dispatch for
  `Q->ne[1] in 2..8`, `Q->ne[0] == 256`, `gqa == 6`, Q8_0 K/V, and call a
  new kernel adapted from the hipfire one to ggml's KV layout (ggml K/V are
  strided tensors with block_q8_0, hipfire's cache layout differs; the dequant
  prefetch must be rewritten).
- Risk: model specific (head_dim 256, gqa 6). Qwen4-35B-A3B and Inkling use
  different shapes, so it would only help Qwen3.8-27B-class dense targets. In
  this fork the Qwen4 path goes through QSA sparse attention instead.
  Whether Avalon's MMA path already splits keys at 4 rows was not measured.

### #998 MTP draft vocab subset -> portable idea, low effort
- hipfire: `crates/hipfire-arch-qwen35/src/draft_vocab.rs`. Copy 65,536 lm_head
  rows (token ids chosen by frequency over public calibration text, special
  and byte tokens forced in) into `lm_head_draft` at load, and draft over
  that. Verify still uses the full head, so greedy output is unchanged.
- Avalon: has `COMMON_SPECULATIVE_TYPE_DRAFT_MTP` in the server and
  `llama_layer_nextn` in `llama-model.h`. The nextn head currently projects
  through the full output matrix (not checked at op level).
- Port shape: build a row-subset of `output.weight` plus an id map at load,
  and map drafted ids back. Needs the tokenizer-hash guard hipfire uses.
- Expected value: scales with vocab size. Qwen3.8 has 248K tokens, so the head
  is ~675 MB per draft step on the 27B. For smaller-vocab models it is
  a small gain. Same caveat: only the draft changes, tau can drop.

## Recommendation (order of attempt on the 7900 XTX)
1. #998 draft vocab subset: smallest change, most portable.
2. #987-style retune: sweep MMVQ RDNA3 params at ncols 2..5 for 4-bit types.
3. #989 attention: only if you run a gqa-6 / head_dim-256 dense model.

## Test plan (needs the 7900 XTX, none of this has run)
- Baseline Avalon MTP run, same model, ctx 1K and 32K, 3 fresh processes.
- Each item behind its own env var, default off. A/B ABBA.
- Check draft acceptance (tau) and greedy output diff for #998.
- Report decode tok/s only for verify-bound runs, since plain decode and
  prefill do not change.

## Not verified
- No compile, no GPU, no benchmark. All gains above are hipfire's own figures
  on its own formats.
- I read the hipfire README/CHANGELOG, the headers of the three kernels and
  draft_vocab.rs, and the Avalon mmvq.cu/fattn.cu dispatch and MTP plumbing.
  I did not read the hipfire kernel bodies line by line or trace Avalon's
  nextn head op by op.
