import argparse
import math
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from mahjong_ai.model import DiscardValueNetwork, device
from mahjong_ai.paths import CHECKPOINT_DIR, PLOT_DIR, ensure_parent
from mahjong_ai.rules import generate_supervised_dataset


def generate_dataset(data_size, seed):
    flat_states, flat_rewards = generate_supervised_dataset(data_size, seed)
    states = np.asarray(flat_states, dtype=np.float32).reshape(data_size, 69)
    rewards = np.asarray(flat_rewards, dtype=np.float32).reshape(data_size, 1)
    order = np.random.default_rng(seed).permutation(data_size)
    return states[order], rewards[order]


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Train a supervised warm-start Mahjong discard model.")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--data-size", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--regenerate-data-each-epoch", action="store_true")
    parser.add_argument("--best-checkpoint", type=str, default=str(CHECKPOINT_DIR / "base_model.pth"))
    parser.add_argument("--final-checkpoint", type=str, default=str(CHECKPOINT_DIR / "base_model_final.pth"))
    parser.add_argument("--plot-path", type=str, default=str(PLOT_DIR / "supervised_loss.png"))
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    model = DiscardValueNetwork().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.99),
    )
    total_steps = args.epochs * math.ceil(args.data_size / args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=total_steps,
        pct_start=0.1,
        anneal_strategy="cos",
        div_factor=10,
        final_div_factor=100,
    )

    best_checkpoint = ensure_parent(args.best_checkpoint)
    final_checkpoint = ensure_parent(args.final_checkpoint)
    plot_path = ensure_parent(args.plot_path)
    loss_history = []
    best_loss = float("inf")
    progress = tqdm(range(args.epochs))
    cached_dataset = None
    if not args.regenerate_data_each_epoch:
        cached_dataset = generate_dataset(args.data_size, args.seed)

    for epoch in progress:
        model.train()
        if cached_dataset is None:
            states, rewards = generate_dataset(args.data_size, args.seed + epoch)
        else:
            states, rewards = cached_dataset
            order = np.random.default_rng(args.seed + epoch).permutation(args.data_size)
            states = states[order]
            rewards = rewards[order]
        states = torch.as_tensor(states, dtype=torch.float32, device=device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=device)

        batch_losses = []
        for start_idx in range(0, args.data_size, args.batch_size):
            end_idx = min(start_idx + args.batch_size, args.data_size)
            outputs = model(states[start_idx:end_idx])
            loss = F.smooth_l1_loss(outputs, rewards[start_idx:end_idx])

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            batch_losses.append(float(loss.item()))

        avg_loss = float(np.mean(batch_losses))
        loss_history.append(avg_loss)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), best_checkpoint)

        progress.set_description(
            f"epoch: {epoch}, loss: {avg_loss:.5f}, lr: {optimizer.param_groups[0]['lr']:.2e}"
        )

    torch.save(model.state_dict(), final_checkpoint)
    _save_loss_plot(loss_history, plot_path)
    print(f"Training finished. Best loss: {best_loss:.4f}")
    print(f"Best checkpoint: {best_checkpoint}")
    print(f"Final checkpoint: {final_checkpoint}")


def _save_loss_plot(loss_history, plot_path):
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history, label="Loss")
    plt.title("Supervised Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(plot_path)
    plt.close()


if __name__ == "__main__":
    main()
