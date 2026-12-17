"""Continuing a pre-routing-version checkpoint must preserve saved training progress."""

from dataclasses import replace

import pytest
import torch

from birkhoff_loop.config import get_preset
from birkhoff_loop.engine.trainer import Trainer


class _Loader:
    def __init__(self):
        self.cursor = 0

    def next_batch(self, device):
        self.cursor += 1
        ids = torch.arange(17, device=device).unsqueeze(0)
        return ids[:, :-1], ids[:, 1:]

    def state_dict(self):
        return {"docs_consumed": self.cursor, "phase": "stable"}

    def load_state_dict(self, state):
        self.cursor = state["docs_consumed"]


def _trainer(cfg):
    return Trainer(cfg, _Loader(), _Loader(), device="cpu", build_canonical_vocab=False)


def test_resume_legacy_moe_and_continue_in_new_directory(tmp_path):
    cfg = get_preset("debug-tiny")
    cfg.out_dir = str(tmp_path / "source")
    cfg.seq_len = 16
    cfg.micro_batch_size = 1
    cfg.grad_accum_steps = 1
    cfg.eval_batches = 1
    cfg.model.routing_version = 1
    cfg.model.use_moe = True
    cfg.model.moe_num_experts = 4
    cfg.model.moe_shared_hidden = 64
    cfg.model.moe_expert_hidden = 64
    original = _trainer(cfg)
    original.train(max_steps=1)
    source = tmp_path / "source" / "latest.pt"
    payload = torch.load(source, weights_only=True)
    del payload["model_config"]["routing_version"]
    for key in (
        "training_config",
        "val_loader_state",
        "loss_guard",
        "cpu_rng",
        "cuda_rng",
        "entered_decay",
        "swa_state",
        "swa_count",
    ):
        del payload[key]
    torch.save(payload, source)
    source_bytes = source.read_bytes()

    cfg = replace(
        cfg,
        model=replace(cfg.model, routing_version=2, gradient_checkpointing=True),
        resume_from=str(source),
        out_dir=str(tmp_path / "continued"),
    )
    resumed = _trainer(cfg)
    assert resumed.cfg.model.routing_version == 1
    assert resumed.step == 1 and resumed.tokens_seen == 16 and resumed.train_loader.cursor == 1
    assert resumed.best_val_loss == original.best_val_loss
    torch.testing.assert_close(
        resumed.raw_model.state_dict(), original.raw_model.state_dict(), atol=0, rtol=0
    )
    for name in ("muon_opt", "adamw_opt"):
        before, after = getattr(original, name).state_dict(), getattr(resumed, name).state_dict()
        assert before["state"]
        torch.testing.assert_close(before, after, atol=0, rtol=0)
    resumed.train(max_steps=2)
    assert resumed.skipped_steps == 0
    assert source.read_bytes() == source_bytes
    continued = tmp_path / "continued" / "latest.pt"
    saved = torch.load(continued, weights_only=True)
    assert saved["step"] == 2 and saved["tokens_seen"] == 32
    assert saved["model_config"]["routing_version"] == 1
    assert saved["train_loader_state"]["docs_consumed"] == 2
    assert saved["loss_guard"][2] == 1
    assert saved["training_config"]["seq_len"] == 16
    with pytest.raises(ValueError, match="Destination already has"):
        _trainer(cfg)
    cfg.resume_from = str(continued)
    assert _trainer(cfg).step == 2
    cfg.grad_accum_steps = 2
    with pytest.raises(ValueError, match="tokens per step"):
        _trainer(cfg)
    cfg.grad_accum_steps = 1
    cfg.model.tokenizer_name = "other"
    with pytest.raises(ValueError, match="tokenizer_name"):
        _trainer(cfg)
    cfg.model.tokenizer_name = "gpt2"
    del saved["muon_state"]
    torch.save(saved, continued)
    with pytest.raises(ValueError, match="optimizer"):
        _trainer(cfg)


def test_explicit_resume_never_starts_from_scratch(tmp_path):
    cfg = get_preset("debug-tiny")
    cfg.out_dir = str(tmp_path)
    cfg.resume_from = str(tmp_path / "latest.pt")
    with pytest.raises(FileNotFoundError, match="Refusing to start"):
        _trainer(cfg)
    assert not list(tmp_path.iterdir())
