"""
监督学习训练基座模型
"""
from tqdm import tqdm
from majiang_cpp import compute_reward, check_win, card_to_index, index_to_card
from game import Count, Heap
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from model import RES_CNN_MODEL, device
import random
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import StepLR
from torch.optim.lr_scheduler import OneCycleLR
import torch.nn.functional as F

# 训练参数
BATCH_SIZE = 512  # 直接使用更大的批次
LEARNING_RATE = 2e-4  # 稍微提高学习率
EPOCHS = 1000
DATA_SIZE = 4096
MAX_GRAD_NORM = 0.5


class CustomLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.smooth_l1 = nn.SmoothL1Loss()

    def forward(self, pred, target):
        return 0.5 * self.mse(pred, target) + 0.5 * self.smooth_l1(pred, target)


if __name__ == "__main__":
    model = RES_CNN_MODEL().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-2,
        betas=(0.9, 0.999)
    )

    # 简化学习率调度器配置
    scheduler = OneCycleLR(
        optimizer,
        max_lr=LEARNING_RATE,
        epochs=EPOCHS,
        steps_per_epoch=DATA_SIZE // BATCH_SIZE,
        pct_start=0.1,
        anneal_strategy='cos',
        div_factor=10,
        final_div_factor=1e4
    )

    criterion = CustomLoss()

    loss_history = []
    best_loss = float('inf')

    process_bar = tqdm(range(EPOCHS))
    for epoch in process_bar:
        model.train()
        states = []
        rewards = []

        # 数据生成部分
        current_data_size = 0
        while current_data_size < DATA_SIZE:
            heap = Heap()
            hand_tiles = Count()
            for _ in range(14):
                tile = heap.draw()
                hand_tiles.add_card(tile)

            available_actions = hand_tiles.get_avaliabe_cards()
            for action in available_actions:
                new_state = hand_tiles.copy()
                new_state.remove_card(action)
                reward = compute_reward(
                    hand_tiles.data, action, new_state.data)

                # 数据增强：添加小噪声
                noise = np.random.normal(0, 0.01, 34)
                hand_data = hand_tiles.data + noise
                hand_data = np.clip(hand_data, 0, 4)  # 确保数值合理

                states.append(np.concatenate(
                    [[card_to_index(action)], hand_data, np.zeros(34)]))
                rewards.append(reward)
                current_data_size += 1
                if current_data_size >= DATA_SIZE:
                    break

        states = np.array(states)
        rewards = np.array(rewards).reshape(-1, 1)

        # 数据打乱和批次处理
        indices = np.random.permutation(len(states))
        states = torch.tensor(states[indices], dtype=torch.float32).to(device)
        rewards = torch.tensor(
            rewards[indices], dtype=torch.float32).to(device)

        num_batches = (len(states) + BATCH_SIZE - 1) // BATCH_SIZE
        batch_losses = []

        for i in range(num_batches):
            start_idx = i * BATCH_SIZE
            end_idx = min((i + 1) * BATCH_SIZE, len(states))

            batch_states = states[start_idx:end_idx]
            batch_rewards = rewards[start_idx:end_idx]

            optimizer.zero_grad()
            outputs = model(batch_states)
            loss = criterion(outputs, batch_rewards)
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)

            optimizer.step()
            scheduler.step()

            batch_losses.append(loss.item())

        avg_loss = np.mean(batch_losses)
        loss_history.append(avg_loss)

        # 只保存最佳模型
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), "best_base_model.pth")

        current_lr = optimizer.param_groups[0]['lr']
        process_bar.set_description(
            f"Epoch: {epoch}, Loss: {avg_loss:.6f}, LR: {current_lr:.2e}"
        )

    # 保存最终模型
    torch.save(model.state_dict(), "final_base_model.pth")
    print(f"Training finished. Best validation loss: {best_loss:.4f}")

    # 绘制训练曲线
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history, label='Loss')
    plt.title('Loss Over Time')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_loss.png')
    plt.close()
