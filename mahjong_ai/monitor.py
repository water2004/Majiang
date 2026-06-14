import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from mahjong_ai.paths import LOG_DIR


def load_history(history_path):
    history = np.load(history_path, allow_pickle=True).item()
    return {
        "finished_rate": list(history["finished_rate"]),
        "avg_reward": list(history["avg_reward"]),
    }


def load_finished_rates(history_path):
    history = load_history(history_path)
    return history["finished_rate"]


def load_average_rewards(history_path):
    history = load_history(history_path)
    return history["avg_reward"]


def moving_average(data, window_size):
    return [np.mean(data[max(0, i - window_size + 1) : i + 1]) for i in range(len(data))]


def dynamic_ylim(data):
    if not data:
        return 0, 100
    current_max = max(data)
    padding = max(10, current_max * 0.15)
    return 0, min(current_max + padding, 100)


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Monitor self-play training history.")
    parser.add_argument("--history-path", type=str, default=str(LOG_DIR / "self_play_history.npy"))
    parser.add_argument("--window-size", type=int, default=5)
    parser.add_argument("--refresh-seconds", type=float, default=10)
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    history_path = Path(args.history_path)
    if not history_path.exists():
        raise FileNotFoundError(f"history file not found: {history_path}")

    plt.ion()
    fig = plt.figure(figsize=(14, 7))
    rate_ax = fig.add_subplot(211)
    reward_ax = fig.add_subplot(212)

    try:
        while True:
            history = load_history(history_path)
            finished_rates = history["finished_rate"]
            average_rewards = history["avg_reward"]
            averages = moving_average(finished_rates, args.window_size)

            rate_ax.clear()
            if finished_rates:
                rate_ax.plot(finished_rates, "o--", alpha=0.3, markersize=4, label="Raw")
                line = rate_ax.plot(averages, linewidth=2.5, label=f"MA({args.window_size})")[0]
                rate_ax.text(
                    0.98,
                    0.96,
                    f"current MA: {averages[-1]:.1f}%",
                    transform=rate_ax.transAxes,
                    ha="right",
                    va="top",
                    color=line.get_color(),
                    bbox=dict(facecolor="white", alpha=0.9, edgecolor="none"),
                )

            rate_ax.set_ylim(dynamic_ylim(finished_rates))
            rate_ax.yaxis.set_major_formatter(PercentFormatter())
            rate_ax.set_title(f"Self-play monitor [{time.strftime('%H:%M:%S')}]")
            rate_ax.set_xlabel("Epoch")
            rate_ax.set_ylabel("Finished game rate")
            rate_ax.grid(True, alpha=0.3)
            if finished_rates:
                rate_ax.legend(loc="lower right")

            reward_ax.clear()
            if average_rewards:
                reward_avg = moving_average(average_rewards, args.window_size)
                reward_ax.plot(average_rewards, "o--", alpha=0.3, markersize=4, label="Raw")
                line = reward_ax.plot(
                    reward_avg,
                    linewidth=2.5,
                    label=f"MA({args.window_size})",
                )[0]
                reward_ax.text(
                    0.98,
                    0.96,
                    f"current MA: {reward_avg[-1]:.3f}",
                    transform=reward_ax.transAxes,
                    ha="right",
                    va="top",
                    color=line.get_color(),
                    bbox=dict(facecolor="white", alpha=0.9, edgecolor="none"),
                )
            else:
                reward_ax.text(
                    0.5,
                    0.5,
                    "No reward history yet",
                    transform=reward_ax.transAxes,
                    ha="center",
                    va="center",
                    color="0.35",
                )
            reward_ax.set_xlabel("Epoch")
            reward_ax.set_ylabel("Average reward/action")
            reward_ax.grid(True, alpha=0.3)
            if average_rewards:
                reward_ax.legend(loc="lower right")
            fig.tight_layout()
            plt.pause(args.refresh_seconds)
    except KeyboardInterrupt:
        print("monitor stopped")


if __name__ == "__main__":
    main()
