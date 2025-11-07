import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.optim import Adam
from model import RES_CNN_MODEL, device
from game import Count,  index_to_card
from majiang_cpp import evaluate_hand, count_waiting_tiles, check_win, is_near_win, card_to_index, index_to_card
# 合成状态矢量


def get_state(hand_tiles, discard_tiles):
    # 将输入的几个矢量合成为一个矢量
    state = np.concatenate([hand_tiles, discard_tiles])
    return state


class Mahjong_Agent:
    def __init__(self):
        self.model = None
        # 手牌
        self.hand_tiles = Count()
        # 打出的牌
        self.hand_out_tiles = Count()

    # 更新模型
    def update_model(self, model):
        self.model = model
        self.model.eval()

    # 摸牌并检查自摸
    def draw_and_check_win(self, card):
        self.hand_tiles.add_card(card)
        return check_win(self.hand_tiles.data)

    # 计算动作效用
    def get_value(self, state, action_index):
        with torch.no_grad():
            input_vec = np.concatenate([[action_index], state])
            input_vec = torch.tensor(
                input_vec, dtype=torch.float32).unsqueeze(0).to(device)
            value = self.model(input_vec)
            return value.cpu().numpy().flatten()

    # 根据模型选择最优动作
    def get_best_action(self, hand_tiles, handout_tiles_data):
        current_state = get_state(hand_tiles.data, handout_tiles_data)
        available_actions = hand_tiles.get_avaliabe_cards()

        if not available_actions:
            return None, -np.inf

        # 批量转换动作为索引
        action_indices = np.array([card_to_index(a)
                                  for a in available_actions])

        # 创建批量输入
        batch_size = len(available_actions)
        states = np.tile(current_state, (batch_size, 1))
        input_vec = np.column_stack([action_indices, states])

        # 转换为tensor并移至GPU
        input_tensor = torch.tensor(input_vec, dtype=torch.float32).to(device)

        # 批量计算所有动作的值
        with torch.no_grad():
            values = self.model(input_tensor).cpu().numpy().flatten()

        # 找出最优动作
        best_idx = np.argmax(values)
        best_action = available_actions[best_idx]
        best_value = values[best_idx]

        return best_action, best_value

    # 根据模型选择手牌打出
    def hand_out(self, handout_tiles):
        best_action, action_value = self.get_best_action(
            self.hand_tiles, handout_tiles)
        # 打出最优动作
        self.hand_tiles.remove_card(best_action)
        self.hand_out_tiles.add_card(best_action)
        return best_action, action_value

    # 根据模型效用值按概率随机选择手牌打出（批量计算版本）
    def hand_out_random(self, handout_tiles):
        current_state = get_state(self.hand_tiles.data, handout_tiles)
        available_actions = self.hand_tiles.get_avaliabe_cards()

        if not available_actions:
            return None, -np.inf

        # 批量转换动作为索引（与get_best_action相同逻辑）
        action_indices = np.array([card_to_index(a)
                                  for a in available_actions])
        batch_size = len(available_actions)

        # 创建批量输入（复用get_best_action的优化逻辑）
        states = np.tile(current_state, (batch_size, 1))
        input_vec = np.column_stack([action_indices, states])

        # 转换为tensor并移至GPU（保持与模型相同的设备）
        input_tensor = torch.tensor(input_vec, dtype=torch.float32).to(device)

        # 单次前向传播计算所有值
        with torch.no_grad():
            values = self.model(input_tensor).cpu().numpy().flatten()

        # 数值稳定处理：转换为概率分布
        values -= values.max()  # 防止指数爆炸
        exp_values = np.exp(values)
        probs = exp_values / exp_values.sum()

        # 依概率随机选择
        selected_idx = np.random.choice(len(available_actions), p=probs)
        action = available_actions[selected_idx]
        action_value = values[selected_idx]

        # 执行打牌操作
        self.hand_tiles.remove_card(action)
        self.hand_out_tiles.add_card(action)
        return action, action_value

    # 处理碰杠胡,'hu'表示胡牌,其他返回打出的牌,如果不要则返回None
    def handle_peng_gang_hu(self, discard_card, handout_tiles):
        # 判断自己能不能碰杠
        card_num = self.hand_tiles.get_num_card(discard_card)
        if card_num < 2:
            return None
        # 判断要牌是否能胡,能胡就要
        hand_tiles = self.hand_tiles.copy()
        hand_tiles.add_card(discard_card)
        if check_win(hand_tiles.data):
            self.hand_tiles.add_card(discard_card)
            return 'hu'

        # 判定是否能杠
        if card_num == 3:
            self.hand_tiles.add_card(discard_card)
            return 'gang'

        # 如果不能胡,先要了再说,反正也可以扔出去
        # 最优动作
        best_action, best_value = self.get_best_action(
            self.hand_tiles, handout_tiles)
        # 如果最有动作是把刚摸的牌打出去,就不要
        if best_action == discard_card:
            return None
        # 否则就要,并打出最优动作
        self.hand_tiles.add_card(discard_card)
        self.hand_tiles.remove_card(best_action)
        self.hand_out_tiles.add_card(best_action)
        return best_action
