"""
IceModel — Next-Generation Recurrent-Depth Transformer.

IceModel extends the Recurrent-Depth Transformer architecture with
seven novel innovations for superior reasoning capability:

  1. MSRD   — Multi-Scale Recurrent Depths
  2. MoDAv2 — Full History Cross-Loop Attention
  3. AEC    — Adaptive Expert Caching
  4. GDLoRA — Gated Delta LoRA depth adaptation
  5. SLU    — Speculative Loop Unrolling
  6. MLCA   — Multi-Level Cache Attention
  7. CDL    — Contrastive Depth Learning

Architecture:
  Input → [Prelude: N× TransformerBlocks, run once]
       → [Recurrent Block: 1 TransformerBlock, looped T times]
         h_{t+1} = A·h_t + B·e + Transformer(h_t, e)
         With: MSRD multi-scale, MoDAv2 history attention, AEC caching,
               GDLoRA depth adaptation, ACT halting, SLU speculation
       → [Coda: M× TransformerBlocks, run once]
       → RMSNorm → LM Head → Output logits
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import IceConfig
from .attention import (
    RMSNorm,
    apply_rope,
    precompute_rope_freqs,
    precompute_mr_rope_freqs,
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
from .moe import MoEFFN


class IceModel(nn.Module):
    """Next-generation Recurrent-Depth Transformer.

    Assembles Prelude, MSRD Recurrent Block, and Coda into a complete
    autoregressive language model with advanced reasoning capabilities.
    """

    def __init__(self, cfg: IceConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Token embedding (weight-tied with LM head)
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.dim)
        nn.init.normal_(self.embedding.weight, std=0.02)

        # RoPE buffers
        freqs_cis = precompute_rope_freqs(cfg.dim // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)
        self.register_buffer("freqs_cis_mla",
            precompute_rope_freqs(cfg.qk_rope_head_dim, cfg.max_seq_len, cfg.rope_theta),
            persistent=False,
        )

        # Multi-Resolution RoPE (for MoDA v2)
        if cfg.attn_type == "moda_v2":
            mr_freqs = precompute_mr_rope_freqs(
                cfg.dim // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta, num_resolutions=3
            )
            for i, f in enumerate(mr_freqs):
                self.register_buffer(f"mr_freqs_cis_{i}", f, persistent=False)

        # ── Prelude ──
        self.prelude = nn.ModuleList([
            TransformerBlock(cfg, use_moe=False)
            for _ in range(cfg.prelude_layers)
        ])

        # ── MSRD Recurrent Block ──
        # Multi-scale: each scale has its own transformer block, LTI, ACT, LoRA
        self.msrd_scales = cfg.msrd_scales
        self.msrd_num_scales = cfg.msrd_num_scales

        self.recurrent_transformer = nn.ModuleList([
            TransformerBlock(cfg, use_moe=True)
            for _ in range(cfg.msrd_num_scales)
        ])
        self.lti_injections = nn.ModuleList([
            LTIInjection(cfg.dim)
            for _ in range(cfg.msrd_num_scales)
        ])
        self.act_haltings = nn.ModuleList([
            ACTHalting(cfg.dim, cfg.act_threshold)
            for _ in range(cfg.msrd_num_scales)
        ])
        self.lora_adapters = nn.ModuleList([
            GatedDeltaLoRA(cfg.dim, cfg.lora_rank, cfg.lora_scale, cfg.use_gated_lora)
            for _ in range(cfg.msrd_num_scales)
        ])

        # MSRD Fusion
        self.msrd_fusion = MSRDFusion(cfg.dim, cfg.msrd_num_scales, cfg.msrd_fusion_type)

        # Fusion RMSNorm
        self.fusion_norm = RMSNorm(cfg.dim)

        # ── Coda ──
        self.coda = nn.ModuleList([
            TransformerBlock(cfg, use_moe=False)
            for _ in range(cfg.coda_layers)
        ])

        # ── Output ──
        self.output_norm = RMSNorm(cfg.dim)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

        # Weight-tie embedding and LM head
        self.lm_head.weight = self.embedding.weight

        # ── Speculative Unroller ──
        self.slu = SpeculativeUnroller(cfg.dim, cfg.slu_num_candidates) if cfg.slu_enabled else None

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _get_freqs(self) -> torch.Tensor:
        """Get the correct RoPE buffer based on attn_type."""
        if self.cfg.attn_type == "mla":
            return self.freqs_cis_mla
        return self.freqs_cis

    def _run_prelude(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
    ) -> torch.Tensor:
        """Run Prelude blocks once."""
        for block in self.prelude:
            x, _ = block(x, freqs_cis)
        return x

    def _run_coda(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
    ) -> torch.Tensor:
        """Run Coda blocks once."""
        for block in self.coda:
            x, _ = block(x, freqs_cis)
        return x

    def _run_msrd_scale(
        self,
        scale_idx: int,
        h: torch.Tensor,
        e: torch.Tensor,
        freqs_cis: torch.Tensor,
        scale_multiplier: int,
        depth_states_history: list[torch.Tensor],
        kv_cache: Optional[dict] = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        """Run one MSRD scale's recurrent loop.

        Returns:
            act_output: ACT-weighted sum of hidden states
            depth_states: list of hidden states per iteration
            total_balance_loss: sum of MoE balance losses
        """
        B, T, D = h.shape
        trans_block = self.recurrent_transformer[scale_idx]
        lti = self.lti_injections[scale_idx]
        act = self.act_haltings[scale_idx]
        lora = self.lora_adapters[scale_idx]

        effective_loops = self.cfg.max_loop_iters * scale_multiplier

        # Initialize halting state
        halting_prob = torch.zeros(B, T, device=h.device)
        still_running = torch.ones(B, T, device=h.device)
        act_sum = torch.zeros_like(h)
        total_balance_loss = torch.tensor(0.0, device=h.device)

        scale_depth_states = []

        for loop_idx in range(effective_loops):
            if not still_running.any():
                break

            # Inject loop index into hidden state
            h_loop = loop_index_embedding(h, loop_idx)

            # Combine hidden state with frozen input
            combined = self.fusion_norm(h_loop + e)

            # Run transformer block
            trans_out, bal_loss = trans_block(
                combined, freqs_cis,
                depth_states=depth_states_history + scale_depth_states if depth_states_history or scale_depth_states else None,
                kv_cache=kv_cache,
                use_aec=True,
            )
            if bal_loss is not None:
                total_balance_loss = total_balance_loss + bal_loss

            # Apply Gated Delta LoRA
            lora_delta = lora(trans_out, loop_idx)
            trans_out = trans_out + lora_delta

            # LTI state update: h = A·h + B·e + trans_out
            h = lti(h, e, trans_out)

            # ACT halting: compute per-position halting probability
            p = act(h) * still_running  # (B, T)

            # Accumulate halting probabilities, clamping to not exceed threshold
            remaining = (1.0 - halting_prob).clamp(min=0)
            p_actual = torch.minimum(p, remaining)
            halting_prob = halting_prob + p_actual

            # Weighted sum: ACT-style accumulation
            act_sum = act_sum + h * p_actual.unsqueeze(-1)

            # Update running mask
            still_running = (halting_prob < self.cfg.act_threshold).float()

            # Store depth state
            scale_depth_states.append(h.clone())

        # If we exhausted loops, add remaining probability mass
        if still_running.any():
            remainder = (1.0 - halting_prob).clamp(min=0)
            act_sum = act_sum + h * (remainder * still_running).unsqueeze(-1)

        return act_sum, scale_depth_states, total_balance_loss

    def forward(
        self,
        input_ids: torch.Tensor,
        n_loops: Optional[int] = None,
        kv_cache: Optional[dict] = None,
    ) -> torch.Tensor:
        """Single forward pass through the full pipeline.

        Args:
            input_ids: (B, T) batch of token index sequences.
            n_loops: override recurrent loop depth. Defaults to cfg.max_loop_iters.
                     Pass a higher value at inference for depth extrapolation.
            kv_cache: optional KV cache dict for autoregressive decoding.

        Returns:
            Raw logits of shape (B, T, vocab_size).
        """
        B, T = input_ids.shape
        freqs_cis = self._get_freqs().to(input_ids.device)

        # Embed
        x = self.embedding(input_ids)

        # ── Prelude ──
        e = self._run_prelude(x, freqs_cis)  # encoded input signal

        # ── Speculative Loop Unrolling ──
        if self.slu is not None and not self.training and n_loops is None:
            predicted_loops = self.slu.predict_loops(e, self.cfg.max_loop_iters * max(self.msrd_scales))
            effective_base_loops = min(predicted_loops // max(1, sum(self.msrd_scales) // len(self.msrd_scales)),
                                       self.cfg.max_loop_iters)
            n_loops = max(1, effective_base_loops)
        else:
            n_loops = n_loops or self.cfg.max_loop_iters

        self.cfg.max_loop_iters = n_loops  # update for this forward pass

        # ── MSRD: Multi-Scale Recurrent Depths ──
        # Each scale runs at its own effective depth (scale_multiplier × n_loops)
        h = e.clone()
        all_scale_outputs = []
        global_depth_states = []
        total_bal_loss = torch.tensor(0.0, device=x.device)

        for s in range(self.msrd_num_scales):
            scale_mult = self.msrd_scales[s]
            scale_h = h.clone()

            # Initialize MoE AEC for this scale
            if hasattr(self.recurrent_transformer[s].ffn, 'init_aec'):
                self.recurrent_transformer[s].ffn.init_aec(B * T, x.device)

            scale_out, scale_depth, bal_loss = self._run_msrd_scale(
                s, scale_h, e, freqs_cis, scale_mult,
                global_depth_states, kv_cache,
            )
            all_scale_outputs.append(scale_out)
            global_depth_states.extend(scale_depth)
            total_bal_loss = total_bal_loss + bal_loss

        # Fuse MSRD outputs
        msrd_output = self.msrd_fusion(all_scale_outputs)
        x = e + msrd_output  # residual from prelude

        # ── Coda ──
        x = self._run_coda(x, freqs_cis)

        # ── Output ──
        x = self.output_norm(x)
        logits = self.lm_head(x)

        # Store balance loss for training
        self._last_balance_loss = total_bal_loss

        return logits

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 128,
        n_loops: Optional[int] = None,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
    ) -> torch.Tensor:
        """Autoregressive text generation with optional speculative depth.

        Args:
            prompt_ids: (B, T_prompt) tokenized prompt.
            max_new_tokens: maximum number of tokens to generate.
            n_loops: override loop depth (higher = deeper reasoning).
            temperature: sampling temperature.
            top_k: top-K filtering (0 to disable).
            top_p: nucleus sampling threshold.
            repetition_penalty: penalty for repeated tokens (>1.0 penalizes).

        Returns:
            Generated token ids of shape (B, T_prompt + max_new_tokens).
        """
        self.eval()
        B, T_prompt = prompt_ids.shape
        device = prompt_ids.device
        generated = prompt_ids.clone()
        kv_cache = {}
        max_seq = self.cfg.max_seq_len

        # If prompt is longer than max feasible, truncate
        if T_prompt > max_seq - max_new_tokens:
            # Process prompt in chunks
            prompt_processed = []
            for start in range(0, T_prompt, max_seq - max_new_tokens):
                chunk = generated[:, start:start + max_seq - max_new_tokens]
                self.forward(chunk, n_loops=n_loops)
            kv_cache = {}

        for step in range(max_new_tokens):
            # Truncate if sequence too long
            if generated.size(1) > max_seq:
                generated = generated[:, -max_seq:]

            # Forward pass on last token (with KV cache)
            logits = self.forward(generated[:, -1:], n_loops=n_loops, kv_cache=kv_cache)
            logits = logits[:, -1, :] / temperature

            # Apply repetition penalty
            if repetition_penalty != 1.0:
                for b in range(B):
                    unique_tokens = set(generated[b].tolist())
                    logits[b, list(unique_tokens)] /= repetition_penalty

            # Top-K filtering
            if top_k > 0:
                topk_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < topk_vals[:, -1:]] = float("-inf")

            # Top-P (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_idx = logits.sort(descending=True)
                cum_probs = sorted_logits.softmax(-1).cumsum(-1)
                remove_mask = cum_probs > top_p
                remove_mask[:, 1:] = remove_mask[:, :-1].clone()
                remove_mask[:, 0] = False
                logits.scatter_(-1, sorted_idx, sorted_logits.masked_fill(remove_mask, float("-inf")))

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_token], dim=1)

            # Check EOS
            if (next_token == 0).all():  # assuming 0 is EOS
                break

        return generated

    def get_spectral_radius(self) -> float:
        """Return the maximum spectral radius across all LTI injections.

        Must be < 1 for stability. Check after training.
        """
        max_rho = 0.0
        for lti in self.lti_injections:
            A = lti.get_A()
            rho = A.abs().max().item()
            max_rho = max(max_rho, rho)
        return max_rho

    @property
    def balance_loss(self) -> torch.Tensor:
        """Get the accumulated MoE balance loss from the last forward pass."""
        return getattr(self, '_last_balance_loss', torch.tensor(0.0))
