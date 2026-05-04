"""
IceConfig — hyperparameter configuration for IceModel.

Ice is a next-generation Recurrent-Depth Transformer (RDT) that extends
the OpenMythos architecture with seven novel innovations:
  1. Multi-Scale Recurrent Depths (MSRD)
  2. MoDA v2 — Full History Cross-Loop Attention
  3. Adaptive Expert Caching (AEC)
  4. Gated Delta LoRA (GDLoRA)
  5. Speculative Loop Unrolling (SLU)
  6. Multi-Level Cache Attention (MLCA)
  7. Contrastive Depth Learning (CDL)
"""

from dataclasses import dataclass, field
from typing import Optional, Literal


@dataclass
class IceConfig:
    """Hyperparameter configuration for IceModel.

    Core:
        vocab_size        — token vocabulary size
        dim               — model hidden dimension
        n_heads           — number of query attention heads
        n_kv_heads        — number of key/value heads (for GQA)
        max_seq_len       — maximum sequence length for RoPE precomputation
        max_loop_iters    — default recurrent loop depth T at inference
        prelude_layers    — standard transformer blocks before the loop
        coda_layers       — standard transformer blocks after the loop
        dropout           — dropout rate (0 = disabled)

    Attention (attn_type selects implementation):
        attn_type              — "gqa" | "mla" | "moda_v2"
        For MLA (DeepSeek-V2 style):
            kv_lora_rank      — compressed KV latent dim stored in cache
            q_lora_rank       — compressed Q latent dim
            qk_rope_head_dim  — per-head dim receiving RoPE
            qk_nope_head_dim  — per-head dim without RoPE
            v_head_dim        — per-head value dim
        For MoDA v2:
            moda_history_window — number of past loop states to attend across
            moda_depth_weight   — decay factor for older loop states

    MoE FFN (used inside the recurrent block):
        n_experts            — total number of routed expert FFNs
        n_shared_experts     — always-active shared experts
        n_experts_per_tok    — top-K experts selected per token
        expert_dim           — hidden dim inside each fine-grained expert
        moe_score_func       — "softmax" | "sigmoid"
        moe_balance_alpha    — expert-level balance loss weight

    MSRD (Multi-Scale Recurrent Depths):
        msrd_num_scales      — number of parallel recurrent blocks
        msrd_scales          — list of loop multipliers per scale (e.g. [1,2,4])
        msrd_fusion_type     — "gated" | "concat" | "weighted_sum"

    AEC (Adaptive Expert Caching):
        aec_enabled          — enable expert decision caching
        aec_cache_threshold  — confidence threshold for cache reuse
        aec_stale_iters      — max iterations before forced re-route

    SLU (Speculative Loop Unrolling):
        slu_enabled          — enable speculative execution
        slu_num_candidates   — number of speculative unroll lengths

    MLCA (Multi-Level Cache Attention):
        mlca_enabled         — enable multi-level KV compression
        mlca_compress_ratio  — compression ratio per level

    Stability & Adaptation:
        act_threshold        — ACT halting threshold (cumulative prob)
        rope_theta           — RoPE base frequency
        lora_rank            — depth-wise LoRA adapter rank
        lora_scale           — base scale for LoRA delta
        use_gated_lora       — enable input-dependent gating for LoRA
        max_output_tokens    — max tokens to generate per forward pass
    """

    # ── Core ──────────────────────────────────────────────────────────
    vocab_size: int = 32000
    dim: int = 2048
    n_heads: int = 16
    n_kv_heads: int = 4
    max_seq_len: int = 4096
    max_loop_iters: int = 16
    prelude_layers: int = 2
    coda_layers: int = 2
    dropout: float = 0.0

    # ── Attention ─────────────────────────────────────────────────────
    attn_type: Literal["gqa", "mla", "moda_v2"] = "mla"
    # MLA params (only used when attn_type="mla")
    kv_lora_rank: int = 512
    q_lora_rank: int = 1536
    qk_rope_head_dim: int = 64
    qk_nope_head_dim: int = 128
    v_head_dim: int = 128
    # MoDA v2 params (only used when attn_type="moda_v2")
    moda_history_window: int = 8
    moda_depth_weight: float = 0.9

    # ── MoE FFN ───────────────────────────────────────────────────────
    n_experts: int = 64
    n_shared_experts: int = 2
    n_experts_per_tok: int = 4
    expert_dim: int = 512
    moe_score_func: Literal["softmax", "sigmoid"] = "softmax"
    moe_balance_alpha: float = 0.001
    moe_n_groups: int = 1  # V3 device-group routing (1=disabled)
    moe_topk_groups: int = 1  # groups to route into (1=no limit)
    moe_route_scale: float = 1.0  # gate-weight scale factor

    # ── MSRD ──────────────────────────────────────────────────────────
    msrd_num_scales: int = 3
    msrd_scales: tuple = (1, 2, 4)
    msrd_fusion_type: Literal["gated", "concat", "weighted_sum"] = "gated"

    # ── AEC ───────────────────────────────────────────────────────────
    aec_enabled: bool = True
    aec_cache_threshold: float = 0.95
    aec_stale_iters: int = 4

    # ── SLU ───────────────────────────────────────────────────────────
    slu_enabled: bool = True
    slu_num_candidates: int = 3
    slu_confidence_threshold: float = 0.85

    # ── MLCA ──────────────────────────────────────────────────────────
    mlca_enabled: bool = True
    mlca_compress_ratio: float = 0.5

    # ── Stability & Adaptation ────────────────────────────────────────
    act_threshold: float = 0.99
    rope_theta: float = 500000.0
    lora_rank: int = 16
    lora_scale: float = 1.0
    use_gated_lora: bool = True
    max_output_tokens: int = 4096

    # ── Training ──────────────────────────────────────────────────────
    cd_lambda: float = 0.0  # contrastive depth loss weight (0=disabled)
    cd_margin: float = 1.0  # margin for contrastive loss
