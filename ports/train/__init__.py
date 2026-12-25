"""ports.train: NumPy ternary-aware (BitNet b1.58 STE) transformer trainer.

Protocol: goldend-osai-omega/1
"""
from .trainer import (
    PROTOCOL,
    init_latent_weights,
    loss_and_grads,
    AdamW,
    cosine_lr,
    save_checkpoint,
    load_checkpoint,
    eval_loss,
    train_loop,
)

__all__ = [
    "PROTOCOL",
    "init_latent_weights",
    "loss_and_grads",
    "AdamW",
    "cosine_lr",
    "save_checkpoint",
    "load_checkpoint",
    "eval_loss",
    "train_loop",
]
