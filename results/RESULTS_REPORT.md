# Birkhoff-Loop Ablation Ladder Results

- **Generated (UTC):** `2026-12-03T18:15:24Z`
- **Pipeline Mode:** `ablation-ladder` (`1.0B` base tokens / `2.0B` for 16-layer `A2`, `6.0B` total tokens on `kjj0/fineweb10B-gpt2`)
- **Hardware:** `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`94.97 GB VRAM`, CC `12.0`, `bfloat16`, `torch.compile`, C++20 native=`True`)

## 1. Training & Held-Out Validation Summary

**Historical results.** These figures predate the routing, gradient, training and evaluation corrections. BPB counted bytes for unscored first tokens. The original JSON is preserved for provenance. These scores do not evaluate the corrected implementation.

All models were evaluated on identical held-out FineWeb10B validation sequences (`Eval Val Loss`, `UTF-8 BPB`, `Eval PPL`).

| ID | Preset | Phys→Log | Total Params | Backbone Params | Tokens | Throughput | Best Val Loss | Eval Val Loss | Legacy BPB | Eval PPL |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1** | `baseline-dense-32l` | 32→32 | 264.1M | 264.1M | 1.0B | 74.6k tok/s | 3.3343 | 3.3519 | 1.1186 | 28.56 |
| **A2** | `baseline-dense-16l` | 16→16 | 153.7M | 153.7M | 2.0B | 125.1k tok/s | 3.2632 | **3.3014** | **1.1036** | **27.15** |
| **A3** | `ablation-loop` | 16→32 | 154.0M | 154.0M | 1.0B | 58.4k tok/s | 3.3636 | 3.3785 | 1.1279 | 29.33 |
| **A4** | `ablation-mhc-loop` | 16→32 | 157.3M | 157.3M | 1.0B | 37.1k tok/s | 3.3399 | 3.3650 | 1.1229 | 28.93 |
| **A5** | **`ablation-full`** | **16→32** | **184.8M** | **157.3M** | **1.0B** | **36.8k tok/s** | **3.3380** | **3.3504** | **1.1172** | **28.51** |

## 2. Paired Moving-Block Bootstrap (`Candidate − Baseline`, 10,000 Replicates)

| Comparison | Mean Δ Loss | 95% Confidence Interval | Fraction of draws ≥ 0 |
| :--- | :---: | :---: | :---: |
| `A5 (Full)` vs. `A3 (Looped)` | **−0.0282** | [−0.0323, −0.0247] | **< 0.0001** |
| `A5 (Full)` vs. `A4 (+mHC-lite)` | **−0.0146** | [−0.0184, −0.0121] | **< 0.0001** |
| `A5 (Full)` vs. `A1 (Dense 32L, 264.1M)` | **−0.0015** | [−0.0044, +0.0034] | 0.3466 |
| `A5 (Full)` vs. `A2 (Dense 16L, 2.0B tok)` | +0.0489 | [+0.0418, +0.0532] | 1.0000 |

The archive labels the last column `p_value_one_sided`. It recorded the fraction of uncentered bootstrap means at or above zero. Values of zero mean zero such draws out of 10,000. The intervals reflect validation sequence resampling for one trained model per arm. They exclude training-seed variation.

## 3. Zero-Retraining Test-Time Loop Extrapolation (`K = 1..5`, Trained at `K = 3`)

| Preset | K=1 | K=2 | K=3 (trained) | K=4 | K=5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ablation-loop` (A3) | 5.4228 | **3.6336** | 3.3441 | 3.5443 | 3.9532 |
| `ablation-mhc-loop` (A4) | **4.8616** | 3.8829 | 3.3286 | 3.5460 | 3.9324 |
| **`ablation-full` (A5)** | 5.0862 | 3.7885 | **3.3121** | **3.4980** | **3.8993** |

## 4. Key Findings

1. A5 used 30.0% fewer total parameters and 40.4% fewer backbone parameters than A1. The archived loss difference of −0.0015 nats has an interval spanning zero. This comparison does not establish superiority or equivalence.
2. The A3 to A4 and A4 to A5 decreases were 0.0135 and 0.0146 nats from displayed values. A4 versus A3 had no direct interval. An Engram-only arm would be needed to separate interactions. The A5 versus A4 throughput ratio implies approximately 1.0% more time per fixed-size step.
3. A2 had the lowest evaluation loss with twice the base token budget. Even the old proxy gave 1.3243 × 10¹⁸ FLOPs for A2 and 1.3633 × 10¹⁸ for A5. That proxy omitted vocabulary projections, attention products and auxiliary work.
4. The pass sweep used a subset of validation batches. Its losses differ from the main table. Every looped run reached its minimum at K = 3. At K = 4, A5 increased by 0.1859 nats. Variable-pass training remains an experiment.
