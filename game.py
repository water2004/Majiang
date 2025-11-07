import random
import numpy as np
import torch
import numba as nb
from majiang_cpp import check_win, card_to_index, index_to_card
# 34种牌
# wan_str = ["w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8", "w9"]
# tiao_str = ["l1", "l2", "l3", "l4", "l5", "l6", "l7", "l8", "l9"]
# tong_str = ["o1", "o2", "o3", "o4", "o5", "o6", "o7", "o8", "o9"]
# feng_str = ["e", "s", "w", "n"]
# jian_str = ["z", "f", "b"]


class Count:
    def __init__(self):
        # 统一使用numpy数组
        self.data = np.zeros(34)  # 34维牌矢量
        # 下标对应关系：0-8为万，9-17为条，18-26为筒，27-30分别为东南西北，31-33分别为中发白

    def add_card(self, card):
        card_index = card_to_index(card)
        self.data[card_index] += 1

    def remove_card(self, card):
        card_index = card_to_index(card)
        self.data[card_index] -= 1

    def add_index(self, index):
        self.data[index] += 1

    def remove_index(self, index):
        self.data[index] -= 1

    def get_num_card(self, card):
        card_index = card_to_index(card)
        return self.data[card_index]

    def get_avaliabe_cards(self):
        """获取可用的牌"""
        card_list = []
        for i in range(34):
            if self.data[i] > 0:
                card_list.append(index_to_card(i))
        return card_list

    def copy(self):
        """复制自己"""
        count = Count()
        count.data = self.data.copy()
        return count

    def print_hand(self):
        """打印手牌"""
        hand_data = self.data
        hand_str = ""
        for i in range(34):
            if hand_data[i] > 0:
                hand_str += index_to_card(i) + " "
        print(hand_str)


class Heap:
    def __init__(self):
        """初始化牌堆"""
        self.rest = Count()
        self.discarded = Count()
        for i in range(34):
            self.rest.data[i] = 4

    def draw(self):
        """从牌堆中抽牌"""
        self_data = self.rest.data
        total = np.sum(self_data)
        if total == 0:
            return None

        rand_num = random.randint(0, total - 1)
        index = 0
        while rand_num - self_data[index] >= 0:
            rand_num -= self_data[index]
            index += 1

        # 从牌堆中移除这张牌
        self.rest.remove_index(index)
        return index_to_card(index)

    # 模拟摸牌,并不是真正的摸牌
    def draw_fake(self):
        """模拟摸牌"""
        self_data = self.rest.data
        total = np.sum(self_data)
        if total == 0:
            return None

        rand_num = random.randint(0, total - 1)
        index = 0
        while rand_num - self_data[index] >= 0:
            rand_num -= self_data[index]
            index += 1

        return index_to_card(index)

    def empty(self):
        """检查牌堆是否为空"""
        return np.all(self.rest.data == 0)
