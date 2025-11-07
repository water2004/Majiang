import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
import random
import numpy as np
from game import Heap
from tqdm import tqdm
from model import RES_CNN_MODEL, device
from agent import Mahjong_Agent, get_state
from torch.optim import Adam
from majiang_cpp import compute_reward, index_to_card, card_to_index
import matplotlib.pyplot as plt
from math import exp


class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6, beta=0.4, device=None):
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")

        # 在GPU上创建tensor
        self.priorities = torch.zeros(capacity, device=self.device)
        self.buffer_inputs = torch.zeros((capacity, 69), device=self.device)
        self.buffer_values = torch.zeros(capacity, device=self.device)
        self.value_counts = {}  # {discretized_key: count}
        self.value_indices = {}  # {discretized_key: [indices in order]}
        self.size = 0
        self.pos = 0  # 添加pos来跟踪当前位置

    def _get_discretized_key(self, value):
        """将浮点数值转换为离散化的整数键"""
        if isinstance(value, torch.Tensor):
            value = value.item()
        # 将值乘以10并四舍五入到整数，作为字典键
        return int(round(float(value) * 10))

    def _find_most_frequent_value(self):
        """找到样本数量最多的键"""
        max_count = -1
        max_key = None
        for key, count in self.value_counts.items():
            if count > max_count:
                max_count = count
                max_key = key
        return max_key

    def add(self, input_vec, action_value, error=None):
        # 获取离散化的键
        discrete_key = self._get_discretized_key(action_value)

        # 转换为GPU tensor
        input_tensor = torch.as_tensor(
            input_vec, dtype=torch.float32, device=self.device)
        value_tensor = torch.as_tensor(
            action_value, dtype=torch.float32, device=self.device)
        priority = 1.0 if error is None else (abs(error) + 1e-6) ** self.alpha

        if self.size < self.capacity:
            # 缓冲区未满，直接添加
            insert_pos = self.size
            self.size += 1
        else:
            # 缓冲区已满，找到样本最多的值的最旧样本位置
            most_frequent_key = self._find_most_frequent_value()
            if most_frequent_key is None or not self.value_indices[most_frequent_key]:
                # 如果没有找到合适的位置，使用循环覆盖
                insert_pos = self.pos
                self.pos = (self.pos + 1) % self.capacity
            else:
                # 获取并移除最旧的索引
                insert_pos = self.value_indices[most_frequent_key].pop(0)
                # 更新计数
                self.value_counts[most_frequent_key] -= 1
                if self.value_counts[most_frequent_key] == 0:
                    del self.value_counts[most_frequent_key]
                    del self.value_indices[most_frequent_key]

        # 存储新样本
        self.buffer_inputs[insert_pos] = input_tensor
        self.buffer_values[insert_pos] = value_tensor
        self.priorities[insert_pos] = priority

        # 更新新值的计数和索引
        if discrete_key not in self.value_counts:
            self.value_counts[discrete_key] = 0
            self.value_indices[discrete_key] = []
        self.value_counts[discrete_key] += 1
        self.value_indices[discrete_key].append(insert_pos)

    def sample(self, batch_size):
        if self.size < batch_size:
            raise ValueError("Not enough entries to sample")

        # 在GPU上计算采样概率
        probs = self.priorities[:self.size] / self.priorities[:self.size].sum()

        # 采样操作需要在CPU上进行
        probs_cpu = probs.cpu().numpy()
        indices = np.random.choice(self.size, batch_size, p=probs_cpu)
        indices = torch.tensor(indices, device=self.device)

        # 直接在GPU上获取样本
        samples_input = self.buffer_inputs[indices]
        samples_value = self.buffer_values[indices]

        # 在GPU上计算重要性权重
        weights = (self.size * probs[indices]) ** (-self.beta)
        weights /= weights.max()

        return (samples_input, samples_value), indices, weights

    def get_distribution_info(self):
        """返回当前缓冲区中值的分布信息，将离散键转回浮点数"""
        total = sum(self.value_counts.values())
        if total == 0:
            return {}
        return {k/10: v/total for k, v in self.value_counts.items()}

    def __len__(self):
        return self.size


# 一局游戏
def one_turn_game(replay_buffer, model, target_net, epsilon, gamma):
    # 初始化四个玩家和一个牌堆
    players = [Mahjong_Agent() for _ in range(4)]
    heap = Heap()
    # 初始化玩家手牌
    for player in players:
        for _ in range(13):
            player.hand_tiles.add_card(heap.draw())

    # 初始化模型
    for player in players:
        player.update_model(model)

    # 记录上一步的状态和动作
    previos_state = [None] * 4
    previos_action = [None] * 4
    previos_action_value = [0] * 4
    # 初始化state
    for i in range(4):
        hand_tile = players[i].hand_tiles.copy()
        heap_tile = heap.discarded.data
        state = np.concatenate([
            np.zeros(1), hand_tile.data, heap_tile
        ])
        previos_state[i] = state.copy()

    winner = None
    i = 0
    while not heap.empty() and winner is None:  # 修改条件判断
        # 从0号玩家开始轮流进行
        # 摸牌
        card = heap.draw()
        # 如果自摸就更新动作效用
        if players[i].draw_and_check_win(card):
            if previos_state[i] is not None:
                previos_action_value[i] = 4
            winner = i
        else:
            # 打牌
            handout_tiles = heap.discarded.data
            hand_tile = players[i].hand_tiles.copy()
            # 决定探索或利用
            if random.random() < epsilon:
                action, action_value = players[i].hand_out_random(
                    handout_tiles)
            else:
                action, action_value = players[i].hand_out(handout_tiles)
            # 修改状态表示为69维
            state = np.concatenate([
                [card_to_index(action)],  # 动作 (1维)
                hand_tile.data,           # 手牌 (34维)
                heap.discarded.data       # 弃牌 (34维)
            ])
            # 更新效用
            # next_hand_tile = players[i].hand_tiles.data
            heap_tiles = heap.rest.data
            # real_action_value = compute_reward(
            #     hand_tile.data, action, next_hand_tile)

            # 在GPU上批量计算所有可能摸牌的效用
            heap_tiles_tensor = torch.tensor(
                heap_tiles, device=device, dtype=torch.float32)
            if heap_tiles_tensor.sum() == 0:  # 检查是否还有剩余牌
                break

            valid_cards = torch.nonzero(heap_tiles_tensor).squeeze()
            if len(valid_cards.shape) == 0:  # 处理只有一张牌的情况
                valid_cards = valid_cards.unsqueeze(0)

            # 如果有效牌太少，跳过计算未来奖励
            if len(valid_cards) < 2:
                future_action_value = 0
            else:
                # 为每个可能的牌创建一个独立的动作维度
                batch_actions = valid_cards.unsqueeze(1).float()  # [N, 1]

                # 创建批量输入，确保使用float32类型
                batch_hand = torch.tensor(
                    hand_tile.data, device=device, dtype=torch.float32).repeat(len(valid_cards), 1)  # [N, 34]
                batch_hand[torch.arange(len(valid_cards)),
                           valid_cards.long()] += 1
                batch_handout = torch.tensor(
                    handout_tiles, device=device, dtype=torch.float32).repeat(len(valid_cards), 1)  # [N, 34]

                # 组合输入张量 [N, 69] = [N, 1+34+34]
                batch_state = torch.cat(
                    [batch_actions, batch_hand, batch_handout], dim=1).float()

                with torch.no_grad():
                    # 使用目标网络计算Q值
                    target_q_values = target_net(batch_state)
                    best_action_idx = target_q_values.max(1)[1]
                    future_action_value = target_q_values[torch.arange(
                        len(valid_cards)), best_action_idx].max().item()

            # update_value = (real_action_value + gamma *
                    # future_action_value)/(1+gamma)
            update_value = gamma * future_action_value
            # 处理碰杠胡
            ticked = True
            while ticked:
                ticked = False
                for j in range(1, 4):
                    ticker_index = (i+j) % 4

                    handout_tiles = heap.discarded.data
                    ticker_card = players[ticker_index].handle_peng_gang_hu(
                        action, handout_tiles)
                    if ticker_card == 'hu':
                        previos_action_value[ticker_index] = 4
                        winner = ticker_index
                        break
                    elif ticker_card == 'gang':
                        # 杠牌后从当前玩家开始继续打牌
                        i = ticker_index - 1
                        ticked = False
                        break
                    elif ticker_card is not None:
                        i = ticker_index
                        action = ticker_card
                        ticked = True
            # 更新弃牌
            heap.discarded.add_card(action)
        # 更新经验回放缓冲区 - 保持69维输入
        if previos_state[i] is not None:
            input_vec = previos_state[i]  # 已经是69维，不需要修改
            replay_buffer.add(input_vec, previos_action_value[i])
        # 更新上一步状态和动作
        previos_state[i] = state.copy()
        previos_action[i] = action
        previos_action_value[i] = update_value
        # 若存在赢家,更新经验回放缓冲区并结束游戏
        if winner is not None:
            input_vec = previos_state[winner]  # 已经是69维，不需要修改
            replay_buffer.add(
                input_vec, previos_action_value[winner], error=1.0)
            break
        i = (i+1) % 4
    return winner  # 即使游戏未分出胜负也返回None


if __name__ == "__main__":
    # 训练参数定义
    input_dim = 69  # 手牌(34) + 弃牌(34) + 动作(1)
    output_dim = 34  # 每种牌的动作值
    learning_rate = 1e-8
    weight_decay = 0.001  # 添加权重衰减参数
    batch_size = 1024  # 从32增加到64
    epochs = 10000
    gamma = 1.0
    update_target_every = 5  # 每50轮游戏更新一次目标网络
    game_per_update = 100  # 每次更新训练的游戏次数
    bese_model_path = 'model_1600.pth'

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 初始化模型和目标网络，使用RES_CNN_MODEL替换DQNWithNoise
    # 如果有预训练模型，加载预训练模型
    model = RES_CNN_MODEL().to(device)
    target_net = RES_CNN_MODEL().to(device)
    if os.path.exists(bese_model_path):
        print("Load base model")
        model.load_state_dict(torch.load(
            bese_model_path, map_location=device, weights_only=True))
    target_net.load_state_dict(model.state_dict())

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )
    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    #     optimizer, 'min', patience=5)

    # 修改学习率调度器的设置
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        # factor=0.1,      # 每次降低为原来的0.1倍
        patience=1,      # 5个epoch没有改善就降低学习率
        min_lr=1e-12,   # 设置最小学习率
        # verbose=True    # 打印学习率变化信息
    )

    replay_buffer = PrioritizedReplayBuffer(capacity=10000, device=device)

    # 添加数据记录列表
    loss_history = []
    winrate_history = []

    def update_training_plots(loss_history, winrate_history):
        plt.figure(figsize=(12, 5))

        # Loss散点图
        plt.subplot(1, 2, 1)
        plt.scatter(range(len(loss_history)), loss_history,
                    c='blue', alpha=0.5, s=20, label='Loss')
        plt.title('Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)

        # Winrate散点图
        plt.subplot(1, 2, 2)
        plt.scatter(range(len(winrate_history)), winrate_history,
                    c='red', alpha=0.5, s=20, label='Win Rate')
        plt.title('Win Rate')
        plt.xlabel('Epoch')
        plt.ylabel('Win Rate (%)')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig('training_progress.png')
        plt.close()

    best_loss = float('inf')
    process_bar = tqdm(range(epochs))
    for epoch in process_bar:
        # temperature = min(0.05, 1.0 - epoch/epochs)
        temperature = 0.1*exp(-0.01*epoch)
        win_cnt = 0
        tot_game = 0
        for _ in range(game_per_update):
            tot_game += 1
            if one_turn_game(replay_buffer, model, target_net, temperature, gamma) is not None:
                win_cnt += 1

        epoch_loss = 0
        n_batches = len(replay_buffer) // batch_size

        for _ in range(n_batches):
            if len(replay_buffer) < batch_size:
                break

            (input_vec, action_values), indices, weights = replay_buffer.sample(batch_size)
            # 不再需要手动转移到GPU,因为数据已经在GPU上
            current_q = model(input_vec)
            target_q = action_values.unsqueeze(1)

            # 在GPU上计算TD误差
            with torch.no_grad():
                td_errors = torch.abs(current_q - target_q).mean(dim=1)
                replay_buffer.priorities[indices] = td_errors  # 直接更新,无需CPU转换

            # 在GPU上计算带权重的损失
            # losses = F.mse_loss(current_q, target_q, reduction='none')
            losses = F.huber_loss(current_q, target_q, reduction='none')
            loss = (losses * weights.unsqueeze(1)).mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / n_batches if n_batches > 0 else float('inf')
        scheduler.step(avg_loss)

        win_rate = (win_cnt/tot_game)*100
        loss_history.append(avg_loss)
        winrate_history.append(win_rate)

        # 每轮更新图表
        update_training_plots(loss_history, winrate_history)

        # 保存训练数据到文件
        training_data = {
            'epoch': list(range(len(loss_history))),
            'loss': loss_history,
            'winrate': winrate_history
        }
        np.save('training_history.npy', training_data)

        if avg_loss < best_loss:
            best_loss = avg_loss
            # 简化模型保存
            torch.save(model.state_dict(), 'model.pth')
        if (epoch+1) % 100 == 0:
            torch.save(model.state_dict(), f'model_{epoch+1}.pth')

        # 软更新目标网络，tau控制更新速度（通常取0.001-0.1）
        tau = 1.0
        for target_param, model_param in zip(target_net.parameters(), model.parameters()):
            target_param.data.copy_(
                tau * model_param.data + (1.0 - tau) * target_param.data)

        process_bar.set_description(
            f"win: {win_rate:.1f}%, loss: {avg_loss:.4f}, lr: {optimizer.param_groups[0]['lr']:.2e}")
