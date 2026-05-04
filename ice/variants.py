"""
Pre-configured model scales for IceModel.

Each function returns an IceConfig tuned for a specific parameter budget.
Parameter budgets follow the original OpenMythos design but with
Ice-specific enhancements (MSRD scales, AEC, SLU, etc.) pre-enabled.

| Variant   | dim   | Experts | Loop iters | Context | MSRD Scales |
|-----------|-------|---------|------------|---------|-------------|
| ice_1b    | 2048  | 64      | 16         | 4k      | (1,2,4)     |
| ice_3b    | 3072  | 64      | 16         | 4k      | (1,2,4)     |
| ice_10b   | 4096  | 128     | 24         | 8k      | (1,2,4)     |
| ice_50b   | 6144  | 256     | 32         | 8k      | (1,2,4,8)   |
| ice_100b  | 8192  | 256     | 32         | 1M      | (1,2,4,8)   |
| ice_500b  | 12288 | 512     | 48         | 1M      | (1,2,4,8,16)|
| ice_1t    | 16384 | 512     | 64         | 1M      | (1,2,4,8,16)|
"""

from .config import IceConfig


def ice_1b() -> IceConfig:
    """1B parameter config. Small research/fine-tuning model."""
    return IceConfig(
        vocab_size=32000,
        dim=2048,
        n_heads=16,
        n_kv_heads=4,
        max_seq_len=4096,
        max_loop_iters=16,
        prelude_layers=2,
        coda_layers=2,
        attn_type="mla",
        kv_lora_rank=256,
        q_lora_rank=512,
        qk_rope_head_dim=32,
        qk_nope_head_dim=64,
        v_head_dim=64,
        n_experts=64,
        n_shared_experts=2,
        n_experts_per_tok=4,
        expert_dim=2048,
        act_threshold=0.99,
        rope_theta=500000.0,
        lora_rank=8,
        msrd_num_scales=3,
        msrd_scales=(1, 2, 4),
        aec_enabled=True,
        aec_cache_threshold=0.95,
        slu_enabled=True,
        mlca_enabled=True,
        use_gated_lora=True,
    )


def ice_3b() -> IceConfig:
    """3B parameter config. Compact inference model."""
    return IceConfig(
        vocab_size=32000,
        dim=3072,
        n_heads=24,
        n_kv_heads=6,
        max_seq_len=4096,
        max_loop_iters=16,
        prelude_layers=2,
        coda_layers=2,
        attn_type="mla",
        kv_lora_rank=384,
        q_lora_rank=768,
        qk_rope_head_dim=32,
        qk_nope_head_dim=96,
        v_head_dim=96,
        n_experts=64,
        n_shared_experts=2,
        n_experts_per_tok=4,
        expert_dim=4096,
        act_threshold=0.99,
        rope_theta=500000.0,
        lora_rank=8,
        msrd_num_scales=3,
        msrd_scales=(1, 2, 4),
        aec_enabled=True,
        aec_cache_threshold=0.95,
        slu_enabled=True,
        mlca_enabled=True,
        use_gated_lora=True,
    )


def ice_10b() -> IceConfig:
    """10B parameter config. Mid-scale general model."""
    return IceConfig(
        vocab_size=32000,
        dim=4096,
        n_heads=32,
        n_kv_heads=8,
        max_seq_len=8192,
        max_loop_iters=24,
        prelude_layers=2,
        coda_layers=2,
        attn_type="mla",
        kv_lora_rank=512,
        q_lora_rank=1024,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=128,
        n_experts=128,
        n_shared_experts=2,
        n_experts_per_tok=4,
        expert_dim=5632,
        act_threshold=0.99,
        rope_theta=500000.0,
        lora_rank=16,
        msrd_num_scales=3,
        msrd_scales=(1, 2, 4),
        aec_enabled=True,
        aec_cache_threshold=0.95,
        slu_enabled=True,
        mlca_enabled=True,
        use_gated_lora=True,
    )


def ice_50b() -> IceConfig:
    """50B parameter config. Large reasoning model."""
    return IceConfig(
        vocab_size=32000,
        dim=6144,
        n_heads=48,
        n_kv_heads=8,
        max_seq_len=8192,
        max_loop_iters=32,
        prelude_layers=3,
        coda_layers=3,
        attn_type="mla",
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=128,
        n_experts=256,
        n_shared_experts=4,
        n_experts_per_tok=4,
        expert_dim=9728,
        act_threshold=0.99,
        rope_theta=500000.0,
        lora_rank=32,
        msrd_num_scales=4,
        msrd_scales=(1, 2, 4, 8),
        aec_enabled=True,
        aec_cache_threshold=0.95,
        slu_enabled=True,
        mlca_enabled=True,
        use_gated_lora=True,
    )


def ice_100b() -> IceConfig:
    """100B parameter config. Frontier-class model."""
    return IceConfig(
        vocab_size=32000,
        dim=8192,
        n_heads=64,
        n_kv_heads=8,
        max_seq_len=1000000,
        max_loop_iters=32,
        prelude_layers=4,
        coda_layers=4,
        attn_type="mla",
        kv_lora_rank=512,
        q_lora_rank=2048,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=128,
        n_experts=256,
        n_shared_experts=4,
        n_experts_per_tok=8,
        expert_dim=13568,
        act_threshold=0.99,
        rope_theta=1000000.0,
        lora_rank=64,
        msrd_num_scales=4,
        msrd_scales=(1, 2, 4, 8),
        aec_enabled=True,
        aec_cache_threshold=0.95,
        slu_enabled=True,
        mlca_enabled=True,
        use_gated_lora=True,
        max_output_tokens=131072,
    )


def ice_500b() -> IceConfig:
    """500B parameter config. Ultra-scale MoE model."""
    return IceConfig(
        vocab_size=100000,
        dim=12288,
        n_heads=96,
        n_kv_heads=16,
        max_seq_len=1000000,
        max_loop_iters=48,
        prelude_layers=4,
        coda_layers=4,
        attn_type="mla",
        kv_lora_rank=1024,
        q_lora_rank=3072,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=128,
        n_experts=512,
        n_shared_experts=8,
        n_experts_per_tok=8,
        expert_dim=23040,
        act_threshold=0.99,
        rope_theta=1000000.0,
        lora_rank=128,
        msrd_num_scales=5,
        msrd_scales=(1, 2, 4, 8, 16),
        aec_enabled=True,
        aec_cache_threshold=0.95,
        slu_enabled=True,
        mlca_enabled=True,
        use_gated_lora=True,
        max_output_tokens=131072,
    )


def ice_1t() -> IceConfig:
    """1T parameter config. Maximum scale deity-tier model."""
    return IceConfig(
        vocab_size=200000,
        dim=16384,
        n_heads=128,
        n_kv_heads=16,
        max_seq_len=1000000,
        max_loop_iters=64,
        prelude_layers=6,
        coda_layers=6,
        attn_type="moda_v2",
        kv_lora_rank=2048,
        q_lora_rank=4096,
        qk_rope_head_dim=96,
        qk_nope_head_dim=192,
        v_head_dim=192,
        moda_history_window=16,
        moda_depth_weight=0.85,
        n_experts=1024,
        n_shared_experts=16,
        n_experts_per_tok=16,
        expert_dim=32768,
        moe_score_func="sigmoid",
        moe_balance_alpha=0.0,
        moe_n_groups=8,
        moe_topk_groups=3,
        moe_route_scale=2.5,
        act_threshold=0.995,
        rope_theta=5000000.0,
        lora_rank=256,
        msrd_num_scales=5,
        msrd_scales=(1, 2, 4, 8, 16),
        aec_enabled=True,
        aec_cache_threshold=0.98,
        slu_enabled=True,
        slu_num_candidates=5,
        mlca_enabled=True,
        mlca_compress_ratio=0.3,
        use_gated_lora=True,
        lora_scale=2.0,
        max_output_tokens=262144,
        cd_lambda=0.01,
    )
