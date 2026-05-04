#!/usr/bin/env python3
"""
Ice pretraining on FineWeb-Edu with FSDP + AdamW.

Single GPU:
    python training/pretrain.py

Multi-GPU (auto-detects GPU count):
    torchrun --nproc_per_node=$(python -c "import torch; print(torch.cuda.device_count())") training/pretrain.py

Key design choices:
  - Optimizer: AdamW
  - Dataset: HuggingFaceFW/fineweb-edu (sample-10BT by default)
  - Tokenizer: openai/gpt-oss-20b
  - Precision: bfloat16 on CUDA, float32 on CPU
  - Schedule: Linear warmup (2000 steps) → cosine decay
  - Target: 30B tokens (~Chinchilla-adjusted for looped architecture)
"""

import os
import math
import time
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    ShardingStrategy,
    MixedPrecision,
    FullStateDictConfig,
    StateDictType,
)
from torch.utils.data import IterableDataset, DataLoader, get_worker_info
from contextlib import nullcontext

from datasets import load_dataset

from ice import IceModel
from ice.variants import ice_3b
from ice.tokenizer import IceTokenizer


# ══════════════════════════════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════════════════════════════

class FineWebEduDataset(IterableDataset):
    """Streaming FineWeb-Edu loader yielding fixed-length (input, target) pairs."""

    def __init__(self, encoding, seq_len: int, subset: str, rank: int, world_size: int):
        self.encoding = encoding
        self.seq_len = seq_len
        self.subset = subset
        self.rank = rank
        self.world_size = world_size

    def __iter__(self):
        worker = get_worker_info()
        num_workers = worker.num_workers if worker else 1
        worker_id = worker.id if worker else 0

        total_shards = self.world_size * num_workers
        shard_index = self.rank * num_workers + worker_id

        ds = load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name=self.subset,
            split="train",
            streaming=True,
        ).shard(num_shards=total_shards, index=shard_index)

        buf = []
        for sample in ds:
            buf.extend(self.encoding.encode(sample["text"]))
            while len(buf) >= self.seq_len + 1:
                chunk = buf[: self.seq_len + 1]
                buf = buf[self.seq_len + 1:]
                yield (
                    torch.tensor(chunk[:-1], dtype=torch.long),
                    torch.tensor(chunk[1:], dtype=torch.long),
                )


# ══════════════════════════════════════════════════════════════════════
# LR schedule: linear warmup → cosine decay
# ══════════════════════════════════════════════════════════════════════

def get_lr(step: int, warmup: int, total: int, max_lr: float, min_lr: float) -> float:
    if step < warmup:
        return max_lr * step / warmup
    if step >= total:
        return min_lr
    decay = (step - warmup) / (total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * decay))


# ══════════════════════════════════════════════════════════════════════
# Checkpointing
# ══════════════════════════════════════════════════════════════════════

def save_checkpoint(model, optimizer, step: int, ckpt_dir: str, rank: int):
    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.join(ckpt_dir, f"step_{step:08d}.pt")

    # Gather full state dict
    save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
        state_dict = model.state_dict()

    if rank == 0:
        torch.save({
            "model": state_dict,
            "optimizer": optimizer.state_dict(),
            "step": step,
        }, path)
        print(f"✓ Checkpoint saved: {path}")


# ══════════════════════════════════════════════════════════════════════
# Train
# ══════════════════════════════════════════════════════════════════════

def main():
    # Distributed setup
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    if world_size > 1:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        torch.cuda.set_device(local_rank)

    # Hyperparameters
    seq_len = 4096
    batch_size_per_gpu = 4
    grad_accum_steps = 8
    warmup_steps = 2000
    total_steps = 100_000
    max_lr = 3e-4
    min_lr = 3e-5
    weight_decay = 0.1
    max_grad_norm = 1.0
    ckpt_dir = "checkpoints"
    ckpt_every = 5000

    # Create model
    cfg = ice_3b()
    cfg.max_seq_len = seq_len
    cfg.dropout = 0.1
    model = IceModel(cfg).to(device if world_size == 1 else torch.device("cpu"))

    if rank == 0:
        total = sum(p.numel() for p in model.parameters())
        print(f"Ice 3B — {total:,} parameters")
        print(f"World size: {world_size}, Batch size: {batch_size_per_gpu}, "
              f"Grad accum: {grad_accum_steps}")
        print(f"Effective batch: {world_size * batch_size_per_gpu * grad_accum_steps * seq_len:,} tokens/step")

    # FSDP wrapping (multi-GPU only)
    if world_size > 1:
        mp_policy = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.float32,
        ) if torch.cuda.is_available() else None

        model = FSDP(
            model,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            mixed_precision=mp_policy,
            device_id=local_rank if torch.cuda.is_available() else None,
        )

    # Tokenizer
    tokenizer = IceTokenizer()

    # Dataset
    dataset = FineWebEduDataset(
        encoding=tokenizer,
        seq_len=seq_len,
        subset="sample-10BT",
        rank=rank,
        world_size=world_size,
    )
    dataloader = DataLoader(dataset, batch_size=batch_size_per_gpu, num_workers=2)

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=max_lr,
        betas=(0.9, 0.95),
        weight_decay=weight_decay,
    )

    # Mixed precision
    scaler = None
    autocast_ctx = nullcontext()
    if torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        scaler = torch.cuda.amp.GradScaler()
        autocast_ctx = torch.cuda.amp.autocast(dtype=torch.float16)

    # Training loop
    model.train()
    step = 0
    data_iter = iter(dataloader)
    tokens_processed = 0
    t_start = time.time()

    while step < total_steps:
        optimizer.zero_grad()
        accum_loss = 0.0
        accum_bal_loss = 0.0

        for micro_step in range(grad_accum_steps):
            try:
                input_ids, targets = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                input_ids, targets = next(data_iter)

            input_ids = input_ids.to(device)
            targets = targets.to(device)

            with autocast_ctx:
                logits = model(input_ids)
                ce_loss = nn.functional.cross_entropy(
                    logits.view(-1, cfg.vocab_size),
                    targets.view(-1),
                )
                # Add MoE balance loss
                bal_loss = model.balance_loss
                loss = ce_loss + bal_loss if bal_loss is not None else ce_loss
                loss = loss / grad_accum_steps

            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            accum_loss += ce_loss.item()
            if bal_loss is not None:
                accum_bal_loss += bal_loss.item()

        # Gradient clipping
        if scaler:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

        # Learning rate
        lr = get_lr(step, warmup_steps, total_steps, max_lr, min_lr)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # Step
        if scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        tokens_step = world_size * batch_size_per_gpu * grad_accum_steps * seq_len
        tokens_processed += tokens_step
        step += 1

        # Logging
        if rank == 0 and step % 10 == 0:
            elapsed = time.time() - t_start
            tps = tokens_processed / elapsed if elapsed > 0 else 0
            print(
                f"Step {step}/{total_steps} | "
                f"Loss: {accum_loss:.4f} | "
                f"Bal: {accum_bal_loss:.6f} | "
                f"LR: {lr:.2e} | "
                f"Tok/s: {tps:,.0f} | "
                f"ρ(A): {model.get_spectral_radius():.4f}"
            )

        # Checkpoint
        if step % ckpt_every == 0:
            save_checkpoint(model, optimizer, step, ckpt_dir, rank)

    # Final checkpoint
    save_checkpoint(model, optimizer, step, ckpt_dir, rank)

    if rank == 0:
        elapsed = time.time() - t_start
        print(f"\n✓ Training complete! {tokens_processed:,} tokens in {elapsed:.0f}s")
        print(f"  Avg: {tokens_processed / elapsed:,.0f} tok/s")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
