"""
Ice — Next-Generation Recurrent-Depth Transformer.

Ice is a community-driven theoretical reconstruction of advanced
recurrent-depth transformer architectures, implementing seven
novel innovations beyond the original OpenMythos design:

  1. MSRD  : Multi-Scale Recurrent Depths
  2. MoDAv2: Full History Cross-Loop Attention
  3. AEC   : Adaptive Expert Caching
  4. GDLoRA: Gated Delta LoRA depth adaptation
  5. SLU   : Speculative Loop Unrolling
  6. MLCA  : Multi-Level Cache Attention
  7. CDL   : Contrastive Depth Learning

Disclaimer: Ice is an independent, community-driven theoretical
reconstruction based solely on publicly available research. It is
not affiliated with, endorsed by, or connected to Anthropic,
DeepSeek, or any proprietary systems.
"""

from .core import IceModel
from .config import IceConfig
from .attention import (
    RMSNorm,
    GQAttention,
    MLAttention,
    MoDAv2Attention,
    apply_rope,
    precompute_rope_freqs,
    precompute_mr_rope_freqs,
    create_attention,
)
from .recurrent import (
    TransformerBlock,
    LTIInjection,
    ACTHalting,
    GatedDeltaLoRA,
    MSRDFusion,
    SpeculativeUnroller,
    loop_index_embedding,
)
from .moe import MoEFFN, Expert, SharedExpert, DeepSeekGate
from .tokenizer import IceTokenizer
from .variants import (
    ice_1b,
    ice_3b,
    ice_10b,
    ice_50b,
    ice_100b,
    ice_500b,
    ice_1t,
)

__all__ = [
    # Core
    "IceModel",
    "IceConfig",
    # Attention
    "RMSNorm",
    "GQAttention",
    "MLAttention",
    "MoDAv2Attention",
    "apply_rope",
    "precompute_rope_freqs",
    "precompute_mr_rope_freqs",
    "create_attention",
    # Recurrent
    "TransformerBlock",
    "LTIInjection",
    "ACTHalting",
    "GatedDeltaLoRA",
    "MSRDFusion",
    "SpeculativeUnroller",
    "loop_index_embedding",
    # MoE
    "MoEFFN",
    "Expert",
    "SharedExpert",
    "DeepSeekGate",
    # Tokenizer
    "IceTokenizer",
    # Variants
    "ice_1b",
    "ice_3b",
    "ice_10b",
    "ice_50b",
    "ice_100b",
    "ice_500b",
    "ice_1t",
]

__version__ = "0.1.0"
