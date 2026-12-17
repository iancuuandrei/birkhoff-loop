<div align="center">

# Birkhoff-Loop

**A Transformer with 16 physical layers, 32 logical visits and four residual streams.**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![C++20 + OpenMP](https://img.shields.io/badge/C%2B%2B20-OpenMP-00599C?logo=cplusplus&logoColor=white)](native/birkhoff_native.cpp)
[![Triton](https://img.shields.io/badge/Triton-4%20Fused%20Kernels-76B900?logo=nvidia&logoColor=white)](src/birkhoff_loop/model/kernels.py)
[![CI](https://github.com/iancuuandrei/birkhoff-loop/actions/workflows/ci.yml/badge.svg)](https://github.com/iancuuandrei/birkhoff-loop/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-1E3CEB)](LICENSE)

<p>
  <a href="#results-5-way-fineweb10b-ablation"><strong>Results</strong></a> &nbsp;&middot;&nbsp;
  <a href="#whats-next-12b-and-2b-models"><strong>What's Next (1.2B &amp; 2B)</strong></a> &nbsp;&middot;&nbsp;
  <a href="#how-it-works"><strong>How It Works</strong></a> &nbsp;&middot;&nbsp;
  <a href="#quickstart"><strong>Quickstart</strong></a> &nbsp;&middot;&nbsp;
  <a href="docs/MATHEMATICAL_MODEL.md"><strong>Math</strong></a> &nbsp;&middot;&nbsp;
  <a href="https://colab.research.google.com/github/iancuuandrei/birkhoff-loop/blob/main/notebooks/00_colab_autopilot_e2e.ipynb"><strong>Run on Colab</strong></a>
</p>

</div>

---

## What Is Birkhoff-Loop?

Birkhoff-Loop runs eight shared middle layers three times. Four input layers and four output layers bring the total to 32 logical visits from 16 physical layers.

1. **Birkhoff routing** mixes four streams with a convex combination of all 24 permutations. In real arithmetic this linear mix has spectral norm one. The complete model also adds learned updates, so activations and gradients can still grow.
2. **Engram memory** retrieves causal bigrams and trigrams from hash tables and combines them with the current state via learned projections, a gate and a causal convolution.

New models use routing version 2. Use `load_checkpoint` for earlier checkpoints so their table addresses and depth-module numbering are preserved. The [mathematical model](docs/MATHEMATICAL_MODEL.md) covers the finite Sinkhorn derivative, QK clipping, token-level exit objective and optional `exit_threshold` for inference.

---

## Results: 5-Way FineWeb10B Ablation

**Historical runs from December 3, 2026.** The measurements below predate the math fixes. The original BPB scorer omitted each sample’s first token from the likelihood. The original FLOP proxy omitted substantial work. Fresh training and evaluation are needed to measure the corrected system.

All five models were trained from scratch on **FineWeb10B** on a single **NVIDIA RTX PRO 6000 Blackwell (95 GB)** in `bfloat16` with `torch.compile`, `Polar Express NorMuon`, and Warmup-Stable-Decay (`WSD`) cooldown.

![Birkhoff-Loop 5-way ablation results](results/figures/fig1_ablation_ladder.png)

### Benchmark Summary

| Model | Layers (Phys → Log) | Params (Backbone + Engram) | Tokens | Eval Loss ↓ | Perplexity ↓ | Legacy BPB ↓ | Speed (tok/s) | Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Standard 32-layer** (`A1`) | `32 → 32` | `264.1M` (`264.1M + 0`) | `1.0B` | `3.3519` | `28.56` | `1.1186` | `74.6k` | Full-depth dense baseline |
| **Shallow 16-layer** (`A2`) | `16 → 16` | `153.7M` (`153.7M + 0`) | `2.0B` | `3.3014` | `27.15` | `1.1036` | `125.1k` | Lowest loss, twice the tokens |
| **Naive 16-layer loop** (`A3`) | `16 → 32` | `154.0M` (`154.0M + 0`) | `1.0B` | `3.3785` | `29.33` | `1.1279` | `58.4k` | Looped core and depth attention (`+0.77` PPL) |
| **+ Birkhoff routing** (`A4`) | `16 → 32` | `157.3M` (`157.3M + 0`) | `1.0B` | `3.3650` | `28.93` | `1.1229` | `37.1k` | Closes **52%** of the rounded PPL gap (`+3.2M` params) |
| **Birkhoff-Loop Full** (`A5`) | `16 → 32` | **`184.8M`** (`157.3M + 27.5M`) | `1.0B` | **`3.3504`** | **`28.51`** | **`1.1172`** | `36.8k` | Loss within 0.0015 nats of dense 32L |

### Key Findings

- **Parameter savings.** A5 used 30.0% fewer total parameters than A1 and 40.4% fewer excluding Engram. Its observed loss difference was −0.0015 nats. The archived 95% block interval [−0.0044, +0.0034] includes zero. Superiority and practical equivalence remain unresolved.
- **Ablations.** Loss fell by 0.0135 nats from A3 to A4 and another 0.0146 from A4 to A5. The archive has no direct A4 versus A3 bootstrap or Engram-only arm. These differences describe this sequence of additions.
- **Training curves.** A5 had lower validation loss than A1 at 11 of 12 shared steps. A1 had lower loss at the final shared step. A5 ran at 36,750 tokens/s against A4’s 37,130, implying about 1.0% more time per equal-sized step.
- **Token budget.** A2 reached the lowest evaluation loss with twice as many tokens. The archived runs do not establish matched training FLOPs.

![Training trajectories and archived compute proxy](results/figures/fig2_training_curves.png)

![Architecture schematic and inference pass-count sweep](results/figures/fig3_architecture_and_loops.png)

> Full numerical logs, paired bootstrap intervals, and pass-count (`K = 1..5`) sweeps are recorded in [`results/ablation_results.json`](results/ablation_results.json) and [`results/RESULTS_REPORT.md`](results/RESULTS_REPORT.md). All figures above are built in React from that JSON — run `cd viz && npm install && npm run dev` to explore them interactively or `npm run export` to regenerate the 2× Retina PNGs.

---

## What's Next: 1.2B and 2B Models

The next phase scales **Birkhoff-Loop** out of the low-token regime into two sparse Mixture-of-Experts (`20` experts per layer, `torch._grouped_mm`) + large `Engram` models trained on curated 2-stage `WSD` data (`ClimbMix`, `FineMath`, `Code`, and `Cosmopedia`) with the `SmolLM2` (`49k`) tokenizer. Both presets are already implemented, unit-tested, and wired into the CLI and Colab notebooks:

| Phase | Preset | Status | Total Params | Engram | Layer and embedding proxy (32 visits) | Token Target | Focus |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Phase 0** | `ablation-full` (`A5`) | **Done** | `184.8M` | `27.5M` | `265.8M` | `1.0B` FineWeb10B | Five historical runs |
| **Phase 1** | **`scale-1.2b-moe`** (`S1`) | **Next** | **`1.27B`** | `205.5M` | `478.3M` | **`15B`** curated WSD | First billion-scale Birkhoff-Loop MoE + FP8 + full zero-shot evals |
| **Phase 2** | **`scale-2.0b-moe`** (`S2`) | **Planned** | **`1.99B`** | `342.1M` | `722.9M` | **`30B`** curated WSD | Flagship 2B scale + variable-`K` training for test-time loop scaling |

**Key milestones for the 1.2B and 2B runs:**
- **Zero-shot benchmark suite:** Full held-out evaluation on `HellaSwag`, `PIQA`, `ARC-Easy`, `ARC-Challenge`, `WinoGrande`, and `MMLU-Cloze`, plus direct comparison against open small-LM checkpoints (e.g., `Olmicro-275M` / `SmolLM2`).
- **Variable-`K` loop training:** The `185M` ablation trained strictly at `K = 3`, producing a sharp validation optimum at `K = 3` (`3.312`). Sampling `K ∈ {2, 3, 4}` during pretraining/cooldown is planned for `1.2B`/`2B` to test whether extra passes improve accuracy.
- **Blackwell FP8 & kernel fusion:** Fusing the 4-stream Birkhoff mix and running `torchao` FP8 (`--fp8`) to close the throughput gap between looped `mHC-lite` and dense baselines.

Launch commands are already ready:
```bash
# Phase 1: 1.27B Sparse MoE + 205M Engram on curated 2-stage WSD data (15B tokens)
birkhoff-train --preset scale-1.2b-moe --data-source climbmix_wsd --fp8 --out-dir runs/scale_1.2b

# Phase 2: 1.99B Sparse MoE + 342M Engram on curated 2-stage WSD data (30B tokens)
birkhoff-train --preset scale-2.0b-moe --data-source climbmix_wsd --fp8 --out-dir runs/scale_2.0b
```

---

## How It Works

Each component targets a specific failure mode of looped Transformers:

| Component | Problem It Solves | Implementation | Source |
| :--- | :--- | :--- | :--- |
| **Looped Core (`4 + 8×3 + 4`)** | Cuts physical backbone weights by 40% while keeping 32 logical depth passes | Shared 8-layer core, rank-64 `CrossLoopGate` per pass, independent per-visit KV + conv caches, 32-visit Tuned Lens | [`birkhoff_loop.py`](src/birkhoff_loop/model/birkhoff_loop.py) |
| **Birkhoff `mHC-lite` (`BvN`)** | Constrains the linear mix across streams | FP32 convex combination over all $`4! = 24`$ permutation matrices (in real arithmetic, $`\|H_{\mathrm{res}}\|_2 \le 1`$) | [`mhc.py`](src/birkhoff_loop/model/mhc.py) |
| **Loop-Native Attention Residuals** | Lets later loop passes selectively recall earlier depth states instead of overwriting them | Multi-head depth attention (`MHAR`, `H=8`), learned per-head decay (`InfiLoop`), depth window (`ARLoop`), and $v_0$ value anchor | [`attn_res.py`](src/birkhoff_loop/model/attn_res.py) |
| **Conditional `Engram` Memory** | Frees shared core weights from static token/phrase memorization | NFKC-canonicalized 2/3-gram nonlinear rolling hashes into an O(1) lookup table with silent-start context gating | [`engram.py`](src/birkhoff_loop/model/engram.py) |
| **`DIFF V2` Attention & Peri-Norm** | Reduces attention sinks and stabilizes deep/looped gradients | Doubled Q heads through one FlashAttention GQA call (`attn[0::2] - σ(λ)·attn[1::2]`), Peri-Norm, chunked exact `z-loss` | [`primitives.py`](src/birkhoff_loop/model/primitives.py), [`losses.py`](src/birkhoff_loop/model/losses.py) |
| **Gram-NS `NorMuon` + `CWD`** | Reduces rectangular matrix products in the optimizer | Gram-space Polar Express (2 rectangular GEMMs vs. 10), Frobenius row scaling, Cautious Weight Decay, on-device QK-Clip | [`polar_muon.py`](src/birkhoff_loop/optim/polar_muon.py) |

For formal equations and tensor contracts, see [`docs/MATHEMATICAL_MODEL.md`](docs/MATHEMATICAL_MODEL.md) and [`docs/ARCHITECTURE_SPEC.md`](docs/ARCHITECTURE_SPEC.md).

---

## Native C++20 + OpenMP & Fused Triton Kernels

CPU-heavy data auditing, synthetic reasoning generation, rolling N-gram hashing, and paired moving-block bootstrap run in a zero-dependency **C++20 + OpenMP** shared library ([`native/birkhoff_native.cpp`](native/birkhoff_native.cpp)) with automatic Python fallbacks, paired with **4 custom fused Triton GPU kernels** ([`kernels.py`](src/birkhoff_loop/model/kernels.py)). Eager CUDA dispatch can select the handwritten kernels. During `torch.compile` tracing, dispatch uses PyTorch operations. The timing table below predates the new hash and bootstrap statistics.

| Native C++20 Routine (`scripts/benchmark_native.py`) | Workload | Python / PyTorch | C++20 + OpenMP | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| Multi-Hop Cycle Generator (`xoshiro256++`) | 1,024 graphs × 32 nodes | `517.46 ms` | `0.75 ms` | **691.9×** |
| Paired Moving-Block Bootstrap (Prefix-Sum) | 10k replicates × 8k tokens | `80.78 ms` | `0.83 ms` | **97.0×** |
| Binary Shard Auditor (Entropy + OOB + EOT) | 10M `uint16` tokens | `42.61 ms` | `4.78 ms` | **8.9×** |
| Engram 16-Head Causal Rolling Hasher | 65.5k tokens × 16 heads | `2.94 ms` | `1.48 ms` | **2.0×** |

---

## Quickstart

### Local Setup & Tests

```bash
# 1. Create environment and install editable package
uv venv --python 3.12 .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[colab,dev]"

# 2. Build the zero-dependency C++20 + OpenMP native engine (~1s)
python native/build_native.py --force

# 3. Run all architecture, math, C++20 parity, stability, and pipeline tests
pytest -v

# 4. Run an end-to-end smoke test (ingest -> train -> eval -> report)
birkhoff-autopilot --mode smoke-test --work-dir runs/smoke_autopilot
```

### Training, Evaluation & Interactive Figures

```bash
# Download pre-tokenized FineWeb10B shards (10 shards ≈ 1B tokens / ~2 GB)
birkhoff-download --out-dir data/fineweb10B --shards 11

# Reproduce the full 5-way ablation ladder + paired bootstrap + K=1..5 sweep
birkhoff-autopilot --mode ablation-ladder --ablation-tokens 1000000000 --work-dir runs/autopilot --drive-data-dir data/fineweb10B

# Evaluate a checkpoint (loss, loop extrapolation K=1..5, multi-hop, zero-shot)
birkhoff-eval --checkpoint runs/autopilot/runs/05_ablation_full/best.pt --multihop --extrapolate-loops 1 2 3 4 5

# Explore or regenerate the React figures (viz/)
cd viz && npm install && npm run dev      # interactive browser view at http://127.0.0.1:4173
cd viz && npm run build && npm run export # export 2x Retina PNGs to results/figures/
```

### Google Colab Notebooks (Single-Click)

- **00 Full E2E Autopilot (`Runtime → Run all`):** [`notebooks/00_colab_autopilot_e2e.ipynb`](notebooks/00_colab_autopilot_e2e.ipynb) — [Open in Colab](https://colab.research.google.com/github/iancuuandrei/birkhoff-loop/blob/main/notebooks/00_colab_autopilot_e2e.ipynb)
- **01 Token Ingestion & C++20 Audit (Free CPU):** [`notebooks/01_colab_free_cpu_token_ingest.ipynb`](notebooks/01_colab_free_cpu_token_ingest.ipynb) — [Open in Colab](https://colab.research.google.com/github/iancuuandrei/birkhoff-loop/blob/main/notebooks/01_colab_free_cpu_token_ingest.ipynb)
- **02 GPU Benchmark & `A1`–`A5` Ablation Ladder:** [`notebooks/02_colab_gpu_ablations.ipynb`](notebooks/02_colab_gpu_ablations.ipynb) — [Open in Colab](https://colab.research.google.com/github/iancuuandrei/birkhoff-loop/blob/main/notebooks/02_colab_gpu_ablations.ipynb)
- **03 Scaled Sparse MoE `1.27B` / `1.99B` + WSD:** [`notebooks/03_colab_gpu_scale_moe.ipynb`](notebooks/03_colab_gpu_scale_moe.ipynb) — [Open in Colab](https://colab.research.google.com/github/iancuuandrei/birkhoff-loop/blob/main/notebooks/03_colab_gpu_scale_moe.ipynb)

---

## Documentation

- [`docs/MATHEMATICAL_MODEL.md`](docs/MATHEMATICAL_MODEL.md) — Formal equations and proofs for `mHC-lite` (BvN), `MHAR + InfiLoop + ARLoop`, `DIFF V2`, `Engram`, `Derf`, `Dion3` Gram-NS, & `Tuned Lens`.
- [`docs/ARCHITECTURE_SPEC.md`](docs/ARCHITECTURE_SPEC.md) — Tensor shape & precision contracts, per-pass `PassCache`, parameter routing, and the `A1`–`A5` / `S1`–`S2` matrix.
- [`docs/DATA_AND_EVAL_CONTRACT.md`](docs/DATA_AND_EVAL_CONTRACT.md) — Binary shard format (`20240520`), zero-disk streaming, causality contract, Multi-Hop depth eval, and atomic checkpoint recovery.
- [`results/RESULTS_REPORT.md`](results/RESULTS_REPORT.md) — Complete measured ablation tables, paired bootstrap statistics, and `K = 1..5` extrapolation readout.
