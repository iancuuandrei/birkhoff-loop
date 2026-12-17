# Data, Tokenizer, Causality & Evaluation Contract

## 1. Two-Track Pretraining & Tokenizer Strategy

### Track A — Controlled Architecture Ablations (`kjj0/fineweb10B-gpt2`, `GPT-2` 50,304)
Used for the five-way ablation ladder (`A1`–`A5`) with direct `modded-nanogpt` benchmark compatibility:

- **Format:** Exact `llm.c` / `modded-nanogpt` binary specification:
  - Bytes `0..1023`: `256 × int32` header (`header[0] == 20240520` magic, `header[1] == 1` version, `header[2] == num_tokens`).
  - Bytes `1024..EOF`: contiguous `uint16` GPT-2 BPE token IDs (`vocab_size = 50257`, padded to `50304`).
- **Storage & Free-CPU Ingest:** 100M tokens = 200 MB/shard (`40` train shards + `1` val shard = **4.10B tokens ≈ 8.2 GB**, audited in ~49s off Google Drive via C++20 + OpenMP in `01_colab_free_cpu_token_ingest.ipynb`).
- **Loader:** `ShardDataLoader` memory-maps shards via `np.memmap`, tracks exact `(shard_idx, pos)` in checkpoints, and stages required shards to fast local `/content/data` NVMe SSD on Colab.

### Track B — High-Benchmark 2-Stage WSD Curated Streaming (`SmolLM2` 49,152)
Used for `scale-1.2b-moe` (15B tokens) and `scale-2.0b-moe` (30B tokens) to maximize downstream benchmarks (ARC, HellaSwag, PIQA, WinoGrande, MMLU-CF, GSM8K, HumanEval):

- **Why `HuggingFaceTB/SmolLM2-1.7B` (`49,152` vocab) over `GPT-2` / `Qwen3` / `DeepSeek-V3`:**
  - Matches Tao et al. (*Scaling Laws with Vocabulary*, NeurIPS) compute-optimal vocab curve (~43k–50k for 0.3B–2B models at 10B–30B tokens).
  - Avoids GPT-2's broken multi-digit arithmetic and Python indentation splits while avoiding the 100M–155M embedding/LM-head tax and under-trained multilingual tail of 100k–152k tokenizers (`Dolma2`, `DeepSeek-V3`, `Qwen3`).
  - Pluggable via `src/birkhoff_loop/data/tokenizer.py` (`--tokenizer`) for arbitrary HF or `tiktoken` tokenizers.
- **2-Stage WSD Curated Mixtures (`src/birkhoff_loop/data/curated_mix.py`, live-verified ungated HF sources):**
  - **`climbmix_wsd`** *(default max-benchmark research mix; uses CC-BY-NC-4.0 ClimbMix)*:
    - **Stage 1 (WSD Stable, first 85%):** `75%` `karpathy/climbmix-400b-shuffle` + `15%` `OpenCoder-LLM/opc-fineweb-code-corpus` + `10%` `HuggingFaceTB/finemath` (`finemath-4plus`).
    - **Stage 2 (WSD Annealing Decay, final 15% — auto-switched by `Trainer`):** `35%` `climbmix` + `15%` `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`) + `20%` `finemath-4plus` + `20%` `opc-fineweb-code-corpus` + `10%` `HuggingFaceFW/fineweb-edu` (`sample-100BT`).
  - **`permissive_wsd`** *(100% commercially permissive ODC-By / CC-BY-4.0 alternative)*:
    - **Stage 1 (Stable):** `40%` `mlfoundations/dclm-baseline-1.0` + `35%` `fineweb-edu` + `15%` `opc-fineweb-code-corpus` + `10%` `finemath-4plus`.
    - **Stage 2 (Annealing):** `25%` `fineweb-edu` + `15%` `dclm-baseline-1.0` + `15%` `cosmopedia-v2` + `25%` `finemath-4plus` + `20%` `opc-fineweb-code-corpus`.
  - The trainer partitions exact extracted UTF-8 text with a deterministic 64-bit BLAKE2b digest modulo 20. Remainder zero goes to validation and all others to training. This holds across sources, phases and shuffle seeds. It does not remove near duplicates or prove independence from external test sets. Percentages above are source draw probabilities per document. Actual token fractions depend on document length.
  - Resilient per-source fallback automatically redistributes weights if any streaming source experiences a transient Hugging Face hub error.

---

## 2. Strict Causality Contract

Every architectural component is unit-tested to verify **zero future-token leakage** (`tests/test_end_to_end.py::test_strict_autoregressive_causality` and `tests/test_components.py::test_engram_strict_causality_and_silent_start`):

1. **`SmearGate`:** Shifts strictly by $+1$ token with left zero-padding (or `PassCache.smear_state`); never reads $t+1$.
2. **Attention (`DIFF V2` / GQA):** Strictly causal SDPA mask (including multi-token chunked decode offsets).
3. **`CausalShortConv` (`sconv` / Canon-4):** Left-padded by `k - 1 = 3` zeros (or rolling `conv_state`); never reads $t+1$.
4. **`EngramMemory`:** $`N`$-gram hashes at position $`t`$ depend exclusively on $`(\tilde{x}_{t - o + 1}, \dots, \tilde{x}_t)`$ left-padded with a dedicated sentinel in routing version 2.
5. **`mHC-lite`, `Peri-Norm`, & `Block AttnRes`:** Strictly token-wise across streams and depth; zero cross-token mixing.

---

## 3. Evaluation and interpretation

1. Validation averages negative log-likelihood over supervised tokens and omits training penalties. Perplexity is the exponential of that mean. `cum_flops` uses the configured sequence length and the [training cost estimate](MATHEMATICAL_MODEL.md#7-optimizer-and-cost-accounting). Old logs used a smaller proxy.
2. BPB scores all encoded tokens of each nonempty sample, using a start marker for the first prediction. Autopilot decodes contiguous GPT-2 sample text split on EOT markers. The sample can include document fragments at its edges. Tokenizer normalization and window boundaries may change the result.
3. Cloze evaluation uses byte-normalized completion scores. Centered CORE accounts for the number of choices per example. Missing tasks change the set being averaged.
4. Moving-block comparisons require identical tokenizers and sequence digests. The main candidate is compared with eligible baselines. When available, A4 is also compared directly with A3. Intervals describe sampled validation sequences conditional on fixed checkpoints.
5. The pass sweep uses at most eight validation batches per model. The pointer probe encodes the requested hop count in its answer marker. The tuned lens reports KL in nats per token. For independent evaluation, reserve examples excluded from training, probe fitting and checkpoint selection.

## 4. Checkpoint recovery

`latest.pt` records model and optimizer states, step and token counts, supported loader cursors, Torch RNG, the loss-spike guard and decay-tail averaging state. `pre_decay.pt` captures the transition before switching mixtures. `best.pt` and `swa.pt` support evaluation. Checkpoint writes use a temporary file followed by replacement.

Shard cursors support deterministic restoration with unchanged data and batching. Streamed loaders do not serialize prefetched text or token buffers. Curated streaming advances its shuffle seed on restart. A restored step count alone cannot guarantee an identical continuation. Use a fresh run directory for new experiments to avoid mixing old training or evaluation artifacts with corrected runs.

### Continuing an older run

Use `birkhoff-train --resume-from /path/to/latest.pt --preset scale-1.2b-moe --out-dir /path/to/continued` with the original data source, total token budget and effective batch size. A new output directory protects the old checkpoint. On subsequent sessions point `--resume-from` at the new directory's `latest.pt`. The trainer refuses a missing explicit checkpoint, a different existing destination checkpoint, incompatible model settings or a changed number of tokens per step. Microbatch size and accumulation may change together. Gradient checkpointing may change.

For Autopilot in the original run folder, select the same mode, Drive root, run folder, token budget and source. Enable `REQUIRE_RESUME` in notebook 00 or pass `--require-resume` on the CLI. This requires `runs/<run_name>/latest.pt` for each training stage still to run. Check the printed step and token counts. A later log entry cannot restore an optimizer update absent from the checkpoint.

Older model configurations without `routing_version` retain version 1 for the life of the resumed run. The updated training objective and streaming partition apply going forward. The earlier validation history used a different split. Interpret any retained best loss accordingly. Old files lack some recent restart metadata, including RNG and SWA state and the original source name and token budget.
