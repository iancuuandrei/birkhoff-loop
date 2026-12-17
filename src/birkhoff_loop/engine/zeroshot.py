"""Gold-standard small-model evaluation: UTF-8 Bits-Per-Byte (BPB), 6-task Cloze-Formulation
MCQA (`hellaswag`, `piqa`, `arc_easy`, `arc_challenge`, `winogrande`, `mmlu_cloze`), centered
CORE aggregate, and cross-tokenizer HuggingFace external baseline comparator (e.g. Olmicro-275M).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.tokenizer import get_tokenizer

ALL_ZEROSHOT_TASKS: tuple[str, ...] = (
    "hellaswag",
    "piqa",
    "arc_easy",
    "arc_challenge",
    "winogrande",
    "mmlu_cloze",
)

TASK_CHANCE_BASELINES: dict[str, float] = {
    "hellaswag": 0.25,
    "piqa": 0.50,
    "arc_easy": 0.25,
    "arc_challenge": 0.25,
    "winogrande": 0.50,
    "mmlu_cloze": 0.25,
}


@dataclass
class MultipleChoiceExample:
    context: str
    endings: list[str]
    label: int


def _forward_logits(
    model: nn.Module,
    x: torch.Tensor,
    num_passes_override: int | None = None,
) -> torch.Tensor:
    """Unified logits extraction supporting both BirkhoffLoopLM and HF AutoModelForCausalLM."""
    if hasattr(model, "cfg") and hasattr(model, "_logical_schedule"):
        out = model(x, num_passes_override=num_passes_override, return_logits=True)
        return out["logits"]
    out = model(input_ids=x)
    return out.logits if hasattr(out, "logits") else out["logits"]


def _model_max_seq_len(model: nn.Module) -> int:
    if hasattr(model, "cfg") and hasattr(model.cfg, "max_seq_len"):
        return int(model.cfg.max_seq_len)
    if hasattr(model, "config"):
        for attr in ("max_position_embeddings", "n_positions", "seq_length"):
            val = getattr(model.config, attr, None)
            if isinstance(val, int) and val > 0:
                return min(val, 4096)
    return 1024


def _start_id(model: nn.Module, encode_fn: Callable, explicit: int | None) -> int:
    if explicit is not None:
        return explicit
    # Packed pretraining uses an EOT marker before each document.
    eot = getattr(getattr(encode_fn, "__self__", None), "eot_id", None)
    if eot is not None:
        return int(eot)
    config = getattr(model, "config", None)
    for name in ("bos_token_id", "eos_token_id"):
        token = getattr(config, name, None)
        if isinstance(token, int):
            return token
    return 0  # Synthetic encoders without special-token metadata.


def _completion_nll(model, context, ending, limit, device, passes):
    """Score each completion token once, retaining as much prefix as fits per chunk."""
    if limit < 1 or not context or not ending:
        raise ValueError("Scoring requires positive context length, a prefix and a completion")
    ids = context + ending
    total = 0.0
    for start in range(len(context), len(ids), limit):
        stop = min(start + limit, len(ids))
        chunk = ids[max(0, stop - limit - 1) : stop]
        seq = torch.tensor(chunk, dtype=torch.long, device=device).unsqueeze(0)
        n = stop - start
        logits = _forward_logits(model, seq[:, :-1], num_passes_override=passes)
        total += F.cross_entropy(logits[0, -n:].float(), seq[0, -n:], reduction="sum").item()
    return total


@torch.no_grad()
def evaluate_bpb(
    model: nn.Module,
    texts: Sequence[str],
    encode_fn: Callable[[str], list[int]],
    device: torch.device | str = "cpu",
    max_seq_len: int | None = None,
    num_passes_override: int | None = None,
    start_token_id: int | None = None,
) -> dict[str, float]:
    """Compute exact tokenizer-agnostic UTF-8 Bits-Per-Byte (BPB) over raw UTF-8 strings.

    BPB = total_NLL_nats / (ln(2) * total_scored_UTF8_bytes)
    """
    model.eval()
    limit = _model_max_seq_len(model) if max_seq_len is None else min(max_seq_len, _model_max_seq_len(model))
    dev = torch.device(device)
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (dev.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )

    total_nll_nats = 0.0
    total_tokens = 0
    total_utf8_bytes = 0

    start_id = _start_id(model, encode_fn, start_token_id)
    for text in texts:
        if not text:
            continue
        ids = encode_fn(text)
        with amp_ctx:
            total_nll_nats += _completion_nll(model, [start_id], ids, limit, dev, num_passes_override)
        total_tokens += len(ids)
        total_utf8_bytes += len(text.encode("utf-8"))

    if not total_tokens:
        raise ValueError("No text to score")
    bpb = total_nll_nats / (math.log(2.0) * max(1, total_utf8_bytes))
    mean_nats_per_tok = total_nll_nats / max(1, total_tokens)
    return {
        "bpb": float(bpb),
        "loss_nats_per_token": float(mean_nats_per_tok),
        "tokens_scored": float(total_tokens),
        "utf8_bytes": float(total_utf8_bytes),
        "bytes_per_token": float(total_utf8_bytes / max(1, total_tokens)),
    }


@torch.no_grad()
def evaluate_multiple_choice(
    model: nn.Module,
    examples: Sequence[MultipleChoiceExample],
    encode_fn: Callable[[str], list[int]],
    device: torch.device | str = "cpu",
    num_passes_override: int | None = None,
) -> dict[str, float]:
    """Evaluate raw and length-normalized Cloze-Formulation (CF) accuracy."""
    model.eval()
    dev = torch.device(device)
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (dev.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )
    correct_raw = 0
    correct_norm = 0
    total = 0
    max_len = _model_max_seq_len(model)

    chance_sum = 0.0
    for ex in examples:
        if len(ex.endings) < 2 or not 0 <= ex.label < len(ex.endings):
            raise ValueError("Multiple choice requires two or more choices and a valid label")
        chance_sum += 1.0 / len(ex.endings)
        ctx_ids = encode_fn(ex.context) or [_start_id(model, encode_fn, None)]
        raw_scores: list[float] = []
        norm_scores: list[float] = []

        for ending in ex.endings:
            with amp_ctx:
                score = -_completion_nll(model, ctx_ids, encode_fn(ending), max_len, dev, num_passes_override)
            raw_scores.append(score)
            # Byte-length normalization (OLMES-style, tokenizer-agnostic)
            norm_scores.append(score / max(1, len(ending.encode("utf-8"))))

        pred_raw = int(max(range(len(raw_scores)), key=lambda i: raw_scores[i]))
        pred_norm = int(max(range(len(norm_scores)), key=lambda i: norm_scores[i]))
        if pred_raw == ex.label:
            correct_raw += 1
        if pred_norm == ex.label:
            correct_norm += 1
        total += 1

    if not total:
        raise ValueError("No examples to score")
    denom = total
    return {
        "n_examples": float(total),
        "chance": chance_sum / denom,
        "acc": correct_raw / denom,
        "acc_norm": correct_norm / denom,
    }


def compute_centered_core_score(task_results: dict[str, dict[str, float]]) -> float:
    """Compute nanochat-style chance-centered average across evaluated CF tasks.

    Maps random guessing -> 0.0 and perfect accuracy -> 1.0 so 2-way (50% chance)
    and 4-way (25% chance) tasks combine fairly.
    """
    centered: list[float] = []
    for task, metrics in task_results.items():
        if not isinstance(metrics, dict) or "acc_norm" not in metrics:
            continue
        chance = metrics.get("chance", TASK_CHANCE_BASELINES.get(task, 0.25))
        centered.append((float(metrics["acc_norm"]) - chance) / max(1e-6, 1.0 - chance))
    return float(sum(centered) / len(centered)) if centered else 0.0


def load_hf_zeroshot_examples(task: str, max_examples: int = 500) -> list[MultipleChoiceExample]:
    """Load Cloze-Formulation validation examples for 6 small-model signal tasks."""
    from datasets import load_dataset

    examples: list[MultipleChoiceExample] = []
    if task == "hellaswag":
        ds = load_dataset("Rowan/hellaswag", split="validation")
        for row in ds.select(range(min(max_examples, len(ds)))):
            examples.append(
                MultipleChoiceExample(
                    context=row["ctx"],
                    endings=[" " + e for e in row["endings"]],
                    label=int(row["label"]),
                )
            )
    elif task == "piqa":
        # Pure-Parquet mirror (ybisk/piqa uses a deprecated piqa.py script rejected by datasets>=3)
        try:
            ds = load_dataset("baber/piqa", split="validation")
        except Exception:
            ds = load_dataset("lighteval/piqa", split="validation")
        for row in ds.select(range(min(max_examples, len(ds)))):
            examples.append(
                MultipleChoiceExample(
                    context=f"Question: {row['goal']}\nAnswer:",
                    endings=[" " + row["sol1"], " " + row["sol2"]],
                    label=int(row["label"]),
                )
            )
    elif task in ("arc_easy", "arc_challenge"):
        subset = "ARC-Easy" if task == "arc_easy" else "ARC-Challenge"
        ds = load_dataset("allenai/ai2_arc", subset, split="validation")
        for row in ds.select(range(min(max_examples, len(ds)))):
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            if row["answerKey"] not in labels:
                continue
            examples.append(
                MultipleChoiceExample(
                    context=f"Question: {row['question']}\nAnswer:",
                    endings=[" " + t for t in texts],
                    label=labels.index(row["answerKey"]),
                )
            )
    elif task == "winogrande":
        ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
        for row in ds.select(range(min(max_examples, len(ds)))):
            sent = row["sentence"]
            if "_" not in sent:
                continue
            prefix, suffix = sent.split("_", 1)
            # Score prefix + option + suffix via completion after prefix
            examples.append(
                MultipleChoiceExample(
                    context=prefix.rstrip(),
                    endings=[f" {row['option1']}{suffix}", f" {row['option2']}{suffix}"],
                    label=int(row["answer"]) - 1,
                )
            )
    elif task == "mmlu_cloze":
        # OLMES-style Cloze Formulation (pure-Parquet lighteval/mmlu avoids cais/mmlu .py script)
        try:
            ds = load_dataset("lighteval/mmlu", "all", split="validation")
        except Exception:
            ds = load_dataset("cais/mmlu", "all", split="validation")
        for row in ds.select(range(min(max_examples, len(ds)))):
            choices = row["choices"]
            if not choices:
                continue
            examples.append(
                MultipleChoiceExample(
                    context=f"Question: {row['question']}\nAnswer:",
                    endings=[" " + str(c) for c in choices],
                    label=int(row["answer"]),
                )
            )
    else:
        raise ValueError(
            f"Unsupported zero-shot task '{task}'. Choose from: {', '.join(ALL_ZEROSHOT_TASKS)}"
        )
    return examples


def run_zeroshot_suite(
    model: nn.Module,
    tasks: Sequence[str] = ALL_ZEROSHOT_TASKS,
    max_examples: int = 300,
    device: torch.device | str = "cpu",
    num_passes_override: int | None = None,
    tokenizer_name: str | None = None,
    encode_fn: Callable[[str], list[int]] | None = None,
) -> dict[str, Any]:
    if encode_fn is None:
        tok_name = tokenizer_name
        if tok_name is None and hasattr(model, "cfg") and hasattr(model.cfg, "tokenizer_name"):
            tok_name = model.cfg.tokenizer_name
        tok = get_tokenizer(tok_name or "gpt2")
        encode_fn = tok.encode

    results: dict[str, Any] = {}
    for task in tasks:
        try:
            exs = load_hf_zeroshot_examples(task, max_examples=max_examples)
            results[task] = evaluate_multiple_choice(
                model,
                exs,
                encode_fn=encode_fn,
                device=device,
                num_passes_override=num_passes_override,
            )
        except Exception as exc:
            print(f"[zeroshot][warn] Task '{task}' failed ({exc}); continuing remaining tasks.")
            results[f"{task}_error"] = str(exc)
    results["core_centered"] = compute_centered_core_score(results)
    return results


def evaluate_hf_reference(
    repo_id: str = "allenai/olmicro-275m-base",
    revision: str = "stage1-step0001000",
    raw_bpb_texts: Sequence[str] | None = None,
    tasks: Sequence[str] = ALL_ZEROSHOT_TASKS,
    max_examples: int = 300,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Benchmark an external HuggingFace iso-token reference (e.g. Olmicro-275M @ 2.62B tok)
    on identical UTF-8 BPB texts and Cloze-Formulation benchmarks.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device(device)
    dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    tok = AutoTokenizer.from_pretrained(repo_id, revision=revision, trust_remote_code=True)
    tok.model_max_length = 1_000_000_000
    try:
        model = AutoModelForCausalLM.from_pretrained(
            repo_id,
            revision=revision,
            trust_remote_code=True,
            dtype=dtype,
        ).to(dev)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            repo_id,
            revision=revision,
            trust_remote_code=True,
            torch_dtype=dtype,
        ).to(dev)
    model.eval()

    def _enc(s: str) -> list[int]:
        return tok.encode(s, add_special_tokens=False)

    report: dict[str, Any] = {
        "evaluation_version": 2,
        "repo_id": repo_id,
        "revision": revision,
        "n_params": sum(p.numel() for p in model.parameters()),
    }
    if raw_bpb_texts:
        start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
        report["bpb"] = evaluate_bpb(model, raw_bpb_texts, encode_fn=_enc, device=dev, start_token_id=start)
    if tasks:
        report["zeroshot"] = run_zeroshot_suite(
            model,
            tasks=tasks,
            max_examples=max_examples,
            device=dev,
            encode_fn=_enc,
        )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report
