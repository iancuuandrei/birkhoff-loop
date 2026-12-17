# Architecture & Systems Specification — Birkhoff-Loop

## 1. Tensor Contracts & Mixed-Precision Boundaries

| Stage | Tensor Shape | Compute Precision | Notes |
| :--- | :--- | :---: | :--- |
| Scaled + Normed Emb $\to$ `SmearGate` $\to$ Stream Lift | `[B, T, n, D]` (`n=4` w/ mHC-lite, `1` w/o) | `bf16` | `rms_norm(embed(x)*sqrt(D))` + 1-token causal smear + stream lift |
| `mHC-lite` routing | `[B,T,24] -> [B,T,4,4]` | FP32 softmax and grouped sums | Stream writes return the input stream dtype. |
| `Peri-Norm` (`attn_norm` / `attn_post_norm` / `ffn_post_norm`) | `[B, T, D]` | `bf16` (native `F.rms_norm`) | Scales each branch with learned gains |
| `MHAR + InfiLoop + ARLoop` Block AttnRes | `[W, B, T, n, H, d_h] -> [W, B, T, n, H]` | **`fp32`** | `H=8` subspace heads, learned temporal decay, sliding window `W=4` |
| `DIFF V2` Attention (`w_qkv`, SDPA, `w_o`) | `Q: [B, 2h, T, d_h]`, `K/V: [B, h_kv, T, d_h]` | `bf16` / optional `fp8` | Native `enable_gqa=True`, fused Triton cancel+transpose, $v_0$ anchor |
| `EngramMemory` Hash Gather + Gate | `[B, T, H_tot] -> [B, T, D]` | `int64` idx / `bf16` | Tokenizer-agnostic NFKC map; fused Triton/C++20 hash + 1 mega-table gather |
| `SparseMoE` Router Softmax & Dispatch | `[N, E]` / `[N*k, D]` | **`fp32` router** / `bf16` GEMM | `torch._grouped_mm` (2 launches on CUDA); deferred post-step bias update |
| Chunked Linear CE + `z-loss` | `[chunk, V]` | **`fp32` loss** / `bf16` grad | Exact analytical `CE + 1e-5 * logsumexp^2`; retains per-token losses |
| `MTPHead` ($t+2$) & `AdaptiveExitGate` | `[B, T-1, D]` / `[P, B, T]` | `bf16` / `fp32` hazards | Shared `lm_head`, optional thresholded inference |
| `NorMuon` + `Dion3` Gram-NS + `CWD` | `[m, m]` Gram | `fp32` GNS / `fp32` moments | 2 rectangular GEMMs vs 10; full-rank `dion_fraction=1.0` default on 1 GPU |

---

## 2. Per-Pass Cache Contract (`PassCache`)

Mirroring Thinking Machines' *Inkling 2 Mini* (Nov 2026), loop passes **do not share KV or `sconv` states** because latent representations evolve semantically across Pass 1 (parse), Pass 2 (compute), and Pass 3 (verify):

- `PassCache.layer_caches`: list of `L_logical` independent `LayerKVCache(k, v, conv_state)` slots. First use binds the cache to the requested schedule, including extra passes. A schedule change requires a fresh cache.
- `PassCache.recent_tokens`: trailing `max_order - 1` token IDs so `EngramMemory` computes identical causal $N$-gram hashes during single-token decoding as during full-sequence prefill.
- `PassCache.smear_state`: trailing 1-token embedding state `[B, 1, D]` for exact `SmearGate` incremental decoding.
- Verified to `< 1e-4` numerical equivalence in `tests/test_end_to_end.py::test_kv_cache_exact_equivalence_across_loops_and_engram` and `tests/test_stability_and_eval.py::test_olmicro_peri_norm_and_embed_norm_kv_cache_parity` with `Peri-Norm + embed_norm + SmearGate + DIFF V2 + v_0 + mHC-lite + MHAR/InfiLoop/ARLoop + Engram` all active.

---

## 3. Parameter Routing Split (`NorMuon` Gram-NS vs. Fused `AdamW + CWD`)

| Parameter Group | Optimizer | Weight Decay | Rationale |
| :--- | :--- | :---: | :--- |
| 2D hidden linear weights (`w_qkv`, `w_o`, `w_gate_up`, `w_down`, MTP linear weights) | `PolarExpressMuon` (`use_gram_ns=True`, `use_normuon=True`, `use_cautious_wd=True`) | `0.01` (`CWD`) | Gram-space spectral steepest descent + Frobenius-preserving row scaling |
| 3D MoE expert weights (`w_gate_up`, `w_down`, MTP linear weights) | `PolarExpressMuon` (`use_gram_ns=True`, `use_normuon=True`) | `0.01` (`CWD`) | Batched per-expert 2D Gram orthogonalization |
| Engram hash tables (`engrams.*.tables.weight`) | `AdamW (fused)` (`engram_lr`) | `0.0` | Sparse lookup rows must never be orthogonalized or decayed |
| Embeddings, `lm_head`, `mHC`, `BlockAttnRes`, `CrossLoopGate`, `router`, `w_lambda`, `w_gate`, `v_res_logit`, `smear_gate`, `exit_gate`, `embed_norm`, Peri-Norms/Derf, convs | `AdamW (fused)` (`adamw_lr`) | `0.01` (2D) / `0.0` (1D/emb) | Uses separate decay and no-decay groups |

---

## 4. Ablation Matrix & Single-GPU Scaling Presets

| ID | Preset | Tokenizer (`V`) | Phys $\to$ Log | Total Params | Engram | 1-Pass Active | Eff. Looped Active | Tokens | Purpose |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **A1** | `baseline-dense-32l` | `gpt2` (`50,304`) | 32 $\to$ 32 | **264.1M** | 0.0M | 259.4M | **259.4M** | 2B | Dense depth baseline |
| **A2** | `baseline-dense-16l` | `gpt2` (`50,304`) | 16 $\to$ 16 | **153.7M** | 0.0M | 149.0M | **149.0M** | 4B | Shallow baseline with twice the tokens |
| **A3** | `ablation-loop` | `gpt2` (`50,304`) | 16 $\to$ 32 | **154.0M** | 0.0M | 149.0M | **259.4M** | 2B | Looped `4+8×3+4` + `MHAR/InfiLoop/ARLoop` |
| **A4** | `ablation-mhc-loop` | `gpt2` (`50,304`) | 16 $\to$ 32 | **157.3M** | 0.0M | 152.2M | **265.8M** | 2B | `+ mHC-lite` (exact 24-perm BvN streams) |
| **A5** | `ablation-full` | `gpt2` (`50,304`) | 16 $\to$ 32 | **184.8M** | 27.5M | 152.2M | **265.8M** | 2B | Full Birkhoff-Loop (`+ Engram`) |
| **S1** | `scale-1.2b-moe` | `SmolLM2` (`49,152`) | 16 $\to$ 32 | **1.27B** | 205.5M | 263.5M | **478.3M** | 15B | 20E top-2 MoE + Engram + 2-Stage WSD `ClimbMix` |
| **S2** | `scale-2.0b-moe` | `SmolLM2` (`49,152`) | 16 $\to$ 32 | **1.99B** | 342.1M | 391.4M | **722.9M** | 30B | 20E top-2 MoE + Engram + 2-Stage WSD `ClimbMix` |

Total parameters include MTP, exit gates and all Engram components. The active columns are historical proxies counting token embeddings and the selected layer parameters, with the shared core repeated in the looped column. They omit cross-loop modules, Engram and auxiliary heads. See [cost accounting](MATHEMATICAL_MODEL.md#7-optimizer-and-cost-accounting) for the separate operation estimate.

## 5. Execution paths

PyTorch chooses the SDPA backend. Eager CUDA calls may dispatch to custom Triton kernels for four-stream writes, version 2 n-gram hashing, DIFF V2 cancellation and 4×4 Sinkhorn. During `torch.compile` tracing these dispatchers use PyTorch implementations. The compiled training curves alone cannot measure the custom kernels’ contribution.

The optional C++20 engine computes host hashes, pointer-chasing batches, moving-block samples and shard statistics. Rebuild with `python native/build_native.py --force` after updating. A stale library without the versioned hash function falls back to Python.
