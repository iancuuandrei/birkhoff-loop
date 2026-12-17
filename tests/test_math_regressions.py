"""Numerical checks of the training, decoding and evaluation contracts."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from birkhoff_loop.config import get_preset
from birkhoff_loop.data.multihop import MultiHopConfig, generate_multihop_batch
from birkhoff_loop.data.partition import accepts_document
from birkhoff_loop.engine.autopilot import AutopilotRunner
from birkhoff_loop.engine.trainer import load_checkpoint
from birkhoff_loop.engine.tuned_lens import TunedLensSuite, evaluate_tuned_lens
from birkhoff_loop.engine.zeroshot import (
    MultipleChoiceExample,
    compute_centered_core_score,
    evaluate_bpb,
    evaluate_multiple_choice,
)
from birkhoff_loop.model import kernels
from birkhoff_loop.model.birkhoff_loop import BirkhoffLoopLM, PassCache
from birkhoff_loop.model.engram import EngramMemory
from birkhoff_loop.model.mhc import ManifoldHyperConnection
from birkhoff_loop.model.moe import SparseMoE
from birkhoff_loop.model.primitives import QwenGatedAttention, RotaryEmbedding, apply_rope
from birkhoff_loop.native import engram_hash_batch_native, paired_block_bootstrap
from birkhoff_loop.optim.polar_muon import apply_qk_clip
from birkhoff_loop.optim.schedule import WSDSchedule

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() and kernels.HAS_TRITON else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("steps", [1, 3, 15])
def test_finite_sinkhorn_gradient(device, steps):
    torch.manual_seed(7)
    z = torch.randn(67, 4, 4, device=device) * 0.01 + 4 * torch.eye(4, device=device)
    z = z.transpose(-2, -1).requires_grad_()
    out = kernels.fast_sinkhorn_knopp(z, steps)
    upstream = torch.randn_like(z)
    (grad,) = torch.autograd.grad(out, z, upstream)
    # Independent positive-domain reference, deliberately far from a fixed point.
    ref = z.double().exp()
    for _ in range(steps):
        ref = ref / ref.sum(-2, keepdim=True)
        ref = ref / ref.sum(-1, keepdim=True)
    (ref_grad,) = torch.autograd.grad(ref, z, upstream)
    torch.testing.assert_close(out, ref.float(), atol=5e-7, rtol=2e-6)
    assert (grad - ref_grad).norm() / ref_grad.norm() < 5e-6


@pytest.mark.parametrize("device", DEVICES)
def test_amp_preserves_bvn_at_stream_write(device):
    torch.manual_seed(17)
    m = ManifoldHyperConnection(32, alpha_init=2.0).to(device)
    x = torch.randn(2, 17, 4, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast(device, dtype=torch.bfloat16):
        _, hp, h = m.compute_mappings(x)
        assert h.dtype == torch.float32
        assert (h.sum(-1) - 1).abs().max() < 1e-6
        assert (h.sum(-2) - 1).abs().max() < 1e-6
        out = m.write(x, torch.zeros_like(x[:, :, 0]), hp, h)
    expected = (h @ x.float()).bfloat16()
    assert out.dtype == x.dtype
    torch.testing.assert_close(out, expected, rtol=0.01, atol=1e-5)
    out.float().square().mean().backward()
    assert torch.isfinite(m.bias_res.grad).all()


@pytest.mark.parametrize("device", DEVICES)
@torch.no_grad()
def test_qk_clip_on_actual_causal_logits_across_visits(device):
    torch.manual_seed(7)
    attn = QwenGatedAttention(128, 2, 1, 64).to(device)
    rope = RotaryEmbedding(64).to(device)
    attn.q_norm.weight.fill_(6)
    attn.k_norm.weight.fill_(6)
    x = torch.randn(2, 64, 128, device=device)

    def peak():
        q, k, _ = attn.w_qkv(x).split([256, 64, 64], dim=-1)
        q = apply_rope(attn.q_norm(q.view(2, 64, 4, 64).transpose(1, 2)), *rope.get_cos_sin(64))
        k = apply_rope(attn.k_norm(k.unsqueeze(1)), *rope.get_cos_sin(64))
        return ((q @ k.transpose(-1, -2)) / 8).tril().abs().max().item()

    assert peak() > 100
    attn(x, rope, track_max_logit=True)
    attn(torch.zeros_like(x), rope, track_max_logit=True)
    weights = attn.w_qkv.weight.clone()
    assert apply_qk_clip(attn, threshold=100, sync_peak=True) > 100
    assert peak() <= 100.001
    assert torch.equal(weights, attn.w_qkv.weight)
    assert attn.last_max_logit.item() == 0


@pytest.mark.parametrize("device", DEVICES)
def test_hash_alias_causality_and_native_parity(device, monkeypatch):
    eng = EngramMemory(8, 33047, 8, table_size=32771)
    ids = torch.tensor([[10, 275, 2, 3], [10, 33046, 2, 3]])
    args = (eng.hash_mults, eng.hash_active, eng.head_offsets)
    pt = kernels.engram_hash_pytorch(ids, *args, eng.table_size)
    gpu = kernels.fast_engram_hash(ids.to(device), *(a.to(device) for a in args), eng.table_size)
    assert torch.equal(pt, gpu.cpu())
    assert (pt[0] != pt[1]).any(-1).tolist() == [False, True, True, True]
    legacy = kernels.engram_hash_pytorch(ids, *args, eng.table_size, hash_version=1)
    assert torch.equal(legacy[0], legacy[1])
    for fallback in (False, True):
        if fallback:
            monkeypatch.setattr("birkhoff_loop.native._load_library", lambda: None)
        for width in (1, 4):
            actual = engram_hash_batch_native(
                ids[:, :width].numpy(), eng.canonical_map.numpy(), *(a.numpy() for a in args), eng.table_size
            )
            np.testing.assert_array_equal(actual, pt[:, :width].numpy())


@torch.no_grad()
def test_cache_sweep_and_schedule_guard():
    torch.manual_seed(13)
    cfg = get_preset("debug-tiny").model
    model = BirkhoffLoopLM(cfg).eval()
    for e in model.engrams.values():
        e.out_proj.weight.normal_(std=0.1)
    for _, _, layer in model._logical_schedule():
        layer.short_conv.conv.weight.normal_(std=0.1)
    x = torch.randint(0, cfg.vocab_size, (1, 11))
    for k in range(1, 6):
        opts = dict(num_passes_override=k)
        expected = model(x, **opts)["logits"]
        cache = PassCache.create(cfg)
        parts = [model(c, past_cache=cache, **opts)["logits"] for c in x.split([1, 4, 6], dim=1)]
        torch.testing.assert_close(torch.cat(parts, dim=1), expected, atol=2e-5, rtol=1e-5)
        with pytest.raises(ValueError, match="schedule"):
            model(x, past_cache=cache, num_passes_override=k + 1)
        assert cache.layer_caches[0].seq_len == 11


def test_exit_expectation_and_masked_losses():
    torch.manual_seed(3)
    cfg = get_preset("debug-tiny").model
    cfg.ce_chunk_size = 3
    cfg.use_mtp = False
    cfg.z_loss_weight = 0
    model = BirkhoffLoopLM(cfg)
    torch.nn.init.normal_(model.exit_gate.proj.weight, std=0.2)
    x = torch.randint(0, cfg.vocab_size, (2, 5))
    y = torch.randint_like(x, cfg.vocab_size)
    y[:, 1:3] = -100
    result = model(x, targets=y, return_hidden_states=True)
    states = result["hidden_states"]

    def ce(h):
        logits = model.lm_head(model.final_norm(h))
        return F.cross_entropy(logits.transpose(1, 2), y, reduction="none")

    h1, h2 = states[3], states[5]
    q1, q2 = map(model.exit_gate.hazard, (h1, h2))
    probs = torch.stack((q1, (1 - q1) * q2, (1 - q1) * (1 - q2)))
    costs = torch.stack((ce(h1), ce(h2), ce(states[-1])))
    obj = costs[-1] + cfg.exit_loss_weight * (probs * costs).sum(0)
    obj = obj + cfg.exit_entropy_weight * (probs * probs.log()).sum(0)
    torch.testing.assert_close(result["loss"], obj[y != -100].mean())
    result["loss"].backward()
    assert model.exit_gate.proj.weight.grad.norm() > 0
    assert all(m.pseudo_query.grad is not None for m in model.block_attn_res)
    for return_logits in (False, True):
        loss = model(x, targets=torch.full_like(y, -100), return_logits=return_logits)["loss"]
        assert loss.item() == 0


@torch.no_grad()
def test_opt_in_exit_and_legacy_load(tmp_path):
    cfg = get_preset("debug-tiny").model
    cfg.routing_version = 1
    model = BirkhoffLoopLM(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (1, 8))
    old = cfg.to_dict()
    del old["routing_version"]
    torch.save({"model_state": model.state_dict(), "model_config": old}, tmp_path / "v1.pt")
    restored, _ = load_checkpoint(tmp_path / "v1.pt")
    assert restored.engrams["1"].hash_version == 1
    torch.testing.assert_close(restored.eval()(x)["logits"], model(x)["logits"])
    final = model(x, return_hidden_states=True)
    model.exit_gate.proj.bias.fill_(20)
    early = model(x, exit_threshold=0.5, return_hidden_states=True)
    assert len(early["hidden_states"]) == 4
    expected = model.lm_head(model.final_norm(final["hidden_states"][3]))
    torch.testing.assert_close(early["logits"], expected)
    cache = PassCache.create(cfg)
    parts = [model(c, past_cache=cache, exit_threshold=0.5)["logits"] for c in x.chunk(2, dim=1)]
    torch.testing.assert_close(torch.cat(parts, dim=1), expected, atol=1e-5, rtol=1e-5)
    model.exit_gate.proj.bias.fill_(-20)
    torch.testing.assert_close(model(x, exit_threshold=0.5)["logits"], final["logits"])


def test_scored_bytes_and_choice_lengths():
    class Binary(torch.nn.Module):
        def forward(self, input_ids):
            return SimpleNamespace(logits=torch.zeros(*input_ids.shape, 2))

    def encode(s):
        return [ord(c) % 2 for c in s]

    m = Binary()
    metrics = evaluate_bpb(m, ["ab", "a", "ababab"], encode, max_seq_len=1)
    assert metrics["tokens_scored"] == 9
    assert metrics["bpb"] == pytest.approx(1.0)
    assert evaluate_bpb(m, ["é"], encode)["bpb"] == pytest.approx(0.5)
    m.config = SimpleNamespace(max_position_embeddings=2)
    result = evaluate_multiple_choice(m, [MultipleChoiceExample("x", ["aaaa", "a", "aa"], 1)], encode)
    assert result["acc"] == 1
    assert result["chance"] == pytest.approx(1 / 3)
    assert compute_centered_core_score({"arc_easy": {"acc_norm": 1 / 3, "chance": result["chance"]}}) == 0


def test_flop_accounting_and_schedule():
    for name, calls in (("baseline-dense-32l", 2), ("ablation-full", 4)):
        cfg = get_preset(name).model
        with torch.device("meta"):
            model = BirkhoffLoopLM(cfg)
        cost = model.forward_flops_per_token(17)
        assert cost["vocabulary"] == pytest.approx(2 * cfg.vocab_size * cfg.d_model * (calls - 1 / 17))
        assert cost["causal_attention"] == 2 * 18 * cfg.n_logical_layers * cfg.n_heads * 2 * cfg.head_dim
        assert (cost["engram"] > 0) == cfg.use_engram
        assert model.param_summary(17)["est_train_flops_per_token"] == round(3 * sum(cost.values()))
    assert WSDSchedule(10, decay_fraction=0.2).multiplier(9) == pytest.approx(0.05)


def test_holdout_and_bootstrap():
    docs = [str(i) for i in range(1000)]
    train = {t for t in docs if accepts_document(t, "train")}
    val = {t for t in reversed(docs) if accepts_document(t, "val")}
    assert train and val and train.isdisjoint(val) and train | val == set(docs)
    with pytest.raises(ValueError):
        paired_block_bootstrap(np.array([]))
    stat = paired_block_bootstrap(-np.ones(100), n_replicates=99)
    assert stat["fraction_nonnegative"] == 0
    assert stat["p_value_one_sided"] == pytest.approx(0.01)


def test_moe_underflow_with_biased_selection():
    moe = SparseMoE(2, 2, top_k=1, expert_hidden=1, shared_hidden=0)
    with torch.no_grad():
        moe.router.weight.copy_(torch.tensor([[100.0, 0.0], [-100.0, 0.0]]))
        moe.expert_bias.copy_(torch.tensor([-2.0, 2.0]))
        moe.w_gate_up.fill_(1)
        moe.w_down.fill_(1)
    x = torch.tensor([[[1.0, 0.0]]])
    torch.testing.assert_close(moe(x), F.silu(torch.ones_like(x)))


@pytest.mark.parametrize("native", [False, True])
def test_multihop_prompt_encodes_requested_depth(native):
    def generate(hops):
        x, y, _ = generate_multihop_batch(
            4, MultiHopConfig(num_nodes=12, hops=hops), seed=3, use_native=native
        )
        return x, y

    x2, y2 = generate(2)
    x4, y4 = generate(4)
    assert torch.equal(x2[:, :-1], x4[:, :-1])
    assert (x2[:, -1] == 6).all() and (x4[:, -1] == 8).all()
    assert (y2[:, -1] != y4[:, -1]).all()


def test_pairing_requires_identical_sequences_and_tokenizer(tmp_path):
    runner = SimpleNamespace(
        cfg=SimpleNamespace(bootstrap_replicates=50),
        eval_dir=tmp_path,
        _mark_stage=lambda *args: None,
    )
    common = dict(tokenizer="gpt2", sequence_digest="first", seq_losses=[3.0] * 10)
    reports = {
        "ablation-loop": common,
        "ablation-full": dict(common, seq_losses=[2.0] * 10),
        "ablation-mhc-loop": dict(common, seq_losses=[2.5] * 10),
        "wrong_text": dict(common, sequence_digest="other"),
        "wrong_tokenizer": dict(common, tokenizer="other"),
    }
    res = AutopilotRunner._run_paired_bootstrap(runner, reports)
    assert len(res) == 3
    assert res["ablation-mhc-loop_vs_ablation-loop"]["mean_delta"] == -0.5


def test_lens_kl_is_per_token():
    cfg = get_preset("debug-tiny").model
    model = BirkhoffLoopLM(cfg).eval()
    lens = TunedLensSuite(cfg.n_logical_layers, cfg.d_model)
    ids = torch.arange(5).unsqueeze(0)
    loader = SimpleNamespace(next_batch=lambda _: (ids, ids))
    report = evaluate_tuned_lens(model, lens, loader, batches=1)
    with torch.no_grad():
        out = model(ids, return_hidden_states=True)
        a = out["logits"].log_softmax(-1)
        b = model.lm_head(model.final_norm(out["hidden_states"][0])).log_softmax(-1)
        expected = (a.exp() * (a - b)).sum(-1).mean()
    assert report["kl_to_final"][0] == pytest.approx(expected.item(), abs=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_diff_cancellation_gradient(device):
    torch.manual_seed(31)
    a = torch.randn(2, 8, 7, 32, device=device, requires_grad=True)
    logits = torch.randn(2, 7, 4, device=device, requires_grad=True)
    got = kernels.fast_diff_v2_cancel(a, logits)
    ref = kernels.diff_v2_cancel_pytorch(a, logits)
    g = torch.randn_like(ref)
    torch.testing.assert_close(got, ref)
    for actual, expected in zip(
        torch.autograd.grad(got, (a, logits), g), torch.autograd.grad(ref, (a, logits), g), strict=True
    ):
        torch.testing.assert_close(actual, expected)
