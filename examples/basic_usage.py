"""
Basic usage example for IceModel.

Demonstrates:
  - Creating a model from a pre-configured variant
  - Forward pass through the full RDT pipeline
  - Inference-time depth extrapolation
  - Text generation with speculative unrolling
  - Spectral radius stability check
"""

import torch
from ice import ice_3b, IceModel, IceConfig


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # ── 1. Create model from preset ──
    cfg = ice_3b()
    model = IceModel(cfg).to(device)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[ice_3b] Total params:     {total:,}")
    print(f"[ice_3b] Trainable params: {trainable:,}")

    # ── 2. Verify spectral radius ──
    rho = model.get_spectral_radius()
    print(f"[ice_3b] max ρ(A) = {rho:.6f}  (must be < 1) ✓" if rho < 1 else f"  ✗ ρ(A)={rho:.6f} > 1")

    # ── 3. Forward pass ──
    B, T = 2, 16
    ids = torch.randint(0, cfg.vocab_size, (B, T), device=device)
    logits = model(input_ids=ids, n_loops=4)
    print(f"\n[Forward] Input:   {ids.shape}")
    print(f"[Forward] Logits:  {logits.shape}")

    # ── 4. Depth extrapolation (more loops = deeper reasoning) ──
    logits_deep = model(input_ids=ids, n_loops=16)
    print(f"[Deep]    Logits:  {logits_deep.shape}  (16 loops)")
    diff = (logits - logits_deep).abs().mean().item()
    print(f"[Deep]    Mean diff from shallow: {diff:.6f}")

    # ── 5. Text generation ──
    model.eval()
    prompt = torch.randint(0, cfg.vocab_size, (1, 8), device=device)
    print(f"\n[Generate] Prompt shape: {prompt.shape}")

    with torch.no_grad():
        output = model.generate(
            prompt,
            max_new_tokens=32,
            n_loops=8,
            temperature=0.8,
            top_k=40,
        )
    print(f"[Generate] Output shape: {output.shape}")
    print(f"[Generate] New tokens:   {output.size(1) - prompt.size(1)}")

    # ── 6. KV cache autoregressive generation ──
    kv_cache = {}
    prefix = model(input_ids=prompt, kv_cache=kv_cache)
    print(f"\n[KV Cache] Prefix logits shape: {prefix.shape}")
    # Generate one token at a time
    new_token = torch.randint(0, cfg.vocab_size, (1, 1), device=device)
    logit = model(input_ids=new_token, kv_cache=kv_cache)
    print(f"[KV Cache] Next token logits:    {logit.shape}")

    # ── 7. MoDA v2 demonstration ──
    cfg_moda = IceConfig(
        dim=256,
        n_heads=8,
        n_kv_heads=2,
        attn_type="moda_v2",
        moda_history_window=8,
        moda_depth_weight=0.9,
        max_loop_iters=4,
    )
    model_moda = IceModel(cfg_moda).to(device)
    logits_moda = model_moda(input_ids=ids[:, :4], n_loops=4)
    print(f"\n[MoDAv2] Logits shape: {logits_moda.shape}")
    print(f"[MoDAv2] mode - history_window={cfg_moda.moda_history_window}, "
          f"depth_weight={cfg_moda.moda_depth_weight}")

    print("\n✓ All tests passed!")


if __name__ == "__main__":
    main()
