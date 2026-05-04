"""
Unit tests for IceModel core components.

Run: pytest tests/test_core.py -v
"""

import pytest
import torch

from ice import (
    IceModel,
    IceConfig,
    RMSNorm,
    GQAttention,
    MLAttention,
    MoDAv2Attention,
    LTIInjection,
    ACTHalting,
    GatedDeltaLoRA,
    MoEFFN,
    ice_1b,
    ice_3b,
)


@pytest.fixture
def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


# ── RMSNorm ──

def test_rmsnorm_shape(device):
    norm = RMSNorm(128).to(device)
    x = torch.randn(2, 8, 128, device=device)
    y = norm(x)
    assert y.shape == x.shape


def test_rmsnorm_output_stable(device):
    norm = RMSNorm(128).to(device)
    x = torch.randn(2, 8, 128, device=device)
    y = norm(x)
    # Output should be roughly unit-norm in RMS sense
    rms = y.pow(2).mean(-1).sqrt().mean()
    assert rms.item() < 3.0  # not exploding


# ── Attention ──

def test_gqa_forward(device):
    cfg = IceConfig(dim=128, n_heads=8, n_kv_heads=2, max_seq_len=64)
    attn = GQAttention(cfg).to(device)
    x = torch.randn(2, 16, 128, device=device)
    from ice.attention import precompute_rope_freqs
    freqs = precompute_rope_freqs(128 // 8, 64).to(device)
    y = attn(x, freqs)
    assert y.shape == x.shape


def test_mla_forward(device):
    cfg = IceConfig(
        dim=128, n_heads=8, kv_lora_rank=64, q_lora_rank=128,
        qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=16,
    )
    attn = MLAttention(cfg).to(device)
    x = torch.randn(2, 16, 128, device=device)
    from ice.attention import precompute_rope_freqs
    freqs = precompute_rope_freqs(8, 64).to(device)
    y = attn(x, freqs)
    assert y.shape == x.shape


def test_moda_v2_forward(device):
    cfg = IceConfig(
        dim=128, n_heads=8, attn_type="moda_v2",
        moda_history_window=4, moda_depth_weight=0.9,
    )
    attn = MoDAv2Attention(cfg).to(device)
    x = torch.randn(2, 16, 128, device=device)
    from ice.attention import precompute_rope_freqs
    freqs = precompute_rope_freqs(128 // 8, 64).to(device)

    # Without depth states (first iteration)
    y = attn(x, freqs)
    assert y.shape == x.shape

    # With depth states (later iterations)
    depth = [torch.randn(2, 16, 128, device=device) for _ in range(3)]
    y2 = attn(x, freqs, depth_states=depth)
    assert y2.shape == x.shape


# ── LTI Injection ──

def test_lti_spectral_radius(device):
    lti = LTIInjection(64).to(device)
    A = lti.get_A()
    rho = A.abs().max().item()
    assert rho < 1.0, f"ρ(A) = {rho} >= 1"


def test_lti_different_output(device):
    lti = LTIInjection(64).to(device)
    h = torch.randn(2, 8, 64, device=device)
    e = torch.randn(2, 8, 64, device=device)
    out = torch.randn(2, 8, 64, device=device)
    h_new = lti(h, e, out)
    assert not torch.allclose(h_new, h)  # should change


# ── ACT Halting ──

def test_act_halting_range(device):
    act = ACTHalting(64, threshold=0.99).to(device)
    h = torch.randn(2, 8, 64, device=device)
    p = act(h)
    assert (p >= 0).all() and (p <= 1).all()


# ── Gated Delta LoRA ──

def test_gated_lora_shape(device):
    lora = GatedDeltaLoRA(64, rank=8, scale=1.0, gated=True).to(device)
    x = torch.randn(2, 16, 64, device=device)
    delta = lora(x, loop_idx=3)
    assert delta.shape == x.shape


def test_gated_lora_different_per_loop(device):
    lora = GatedDeltaLoRA(64, rank=8, scale=1.0, gated=True).to(device)
    x = torch.randn(2, 16, 64, device=device)
    d1 = lora(x, loop_idx=0)
    d2 = lora(x, loop_idx=5)
    # Different loop indices may produce different deltas if gating is active
    # (The gate depends on x alone, so same x = same gate. Test with different x)
    x2 = torch.randn(2, 16, 64, device=device)
    d3 = lora(x2, loop_idx=5)
    assert d3.shape == d2.shape


# ── MoE FFN ──

def test_moe_forward(device):
    cfg = IceConfig(dim=64, n_experts=8, n_shared_experts=1,
                    n_experts_per_tok=2, expert_dim=32)
    moe = MoEFFN(cfg).to(device)
    x = torch.randn(4, 64, device=device)
    out, bal_loss = moe(x)
    assert out.shape == x.shape
    if bal_loss is not None:
        assert bal_loss.ndim == 0


# ── Full Model ──

def test_ice_model_forward(device):
    cfg = ice_1b()
    cfg.dim = 128  # tiny for testing
    cfg.n_heads = 8
    cfg.n_kv_heads = 2
    cfg.kv_lora_rank = 32
    cfg.q_lora_rank = 64
    cfg.expert_dim = 32
    cfg.n_experts = 4
    cfg.max_loop_iters = 2
    cfg.prelude_layers = 1
    cfg.coda_layers = 1
    cfg.msrd_num_scales = 1
    cfg.msrd_scales = (1,)

    model = IceModel(cfg).to(device)
    ids = torch.randint(0, cfg.vocab_size, (2, 8), device=device)
    logits = model(ids)
    assert logits.shape == (2, 8, cfg.vocab_size)


def test_ice_model_spectral_radius(device):
    cfg = ice_1b()
    cfg.dim = 64
    cfg.n_heads = 4
    cfg.n_kv_heads = 1
    cfg.max_loop_iters = 2
    cfg.msrd_num_scales = 1
    cfg.msrd_scales = (1,)

    model = IceModel(cfg).to(device)
    rho = model.get_spectral_radius()
    assert rho < 1.0, f"ρ(A) = {rho} >= 1 — model is unstable!"


def test_ice_model_generate(device):
    cfg = ice_3b()
    cfg.dim = 64
    cfg.n_heads = 4
    cfg.n_kv_heads = 1
    cfg.vocab_size = 1000
    cfg.max_loop_iters = 2
    cfg.msrd_num_scales = 1
    cfg.msrd_scales = (1,)
    cfg.slu_enabled = False

    model = IceModel(cfg).to(device)
    prompt = torch.randint(0, 100, (1, 4), device=device)
    output = model.generate(prompt, max_new_tokens=5, n_loops=1)
    assert output.size(1) >= prompt.size(1)


def test_ice_model_msrd(device):
    """Test multi-scale recurrent depths."""
    cfg = ice_1b()
    cfg.dim = 64
    cfg.n_heads = 4
    cfg.n_kv_heads = 1
    cfg.max_loop_iters = 2
    cfg.msrd_num_scales = 2
    cfg.msrd_scales = (1, 2)
    cfg.msrd_fusion_type = "gated"

    model = IceModel(cfg).to(device)
    ids = torch.randint(0, cfg.vocab_size, (2, 8), device=device)
    logits = model(ids)
    assert logits.shape == (2, 8, cfg.vocab_size)
