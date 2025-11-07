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


# 一局游戏
def one_turn_game(model0, model1, model2, model3):
    # 初始化四个玩家和一个牌堆
    players = [Mahjong_Agent() for _ in range(4)]
    heap = Heap()
    # 初始化玩家手牌
    for player in players:
        for _ in range(13):
            player.hand_tiles.add_card(heap.draw())

    # 初始化模型
    players[0].update_model(model0)
    players[1].update_model(model1)
    players[2].update_model(model2)
    players[3].update_model(model3)

    winner = None
    i = 0
    while heap.empty() == False and winner is None:
        # 从0号玩家开始轮流进行
        # 摸牌
        card = heap.draw()
        # 如果自摸就更新动作效用
        if players[i].draw_and_check_win(card):
            winner = i
        else:
            # 打牌
            handout_tiles = heap.discarded.data
            action, action_value = players[i].hand_out(handout_tiles)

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
                        winner = ticker_index
                        break
                    elif ticker_card == 'gang':
                        # 杠牌后从当前玩家开始继续打牌
                        i = ticker_index-1
                        ticked = False
                        break
                    elif ticker_card is not None:
                        i = ticker_index
                        action = ticker_card
                        ticked = True

            # 更新弃牌
            heap.discarded.add_card(action)

        if winner is not None:
            break
        i = (i+1) % 4

    return winner


if __name__ == "__main__":
    # 参数
    epochs = 1000  # 训练轮数

    # 初始模型
    static_dict0 = torch.load(
        'final_base_model.pth', map_location=device, weights_only=True)
    model0 = RES_CNN_MODEL()
    model0.load_state_dict(static_dict0)
    model0.to(device)

    static_dict1 = torch.load(
        'final_base_model.pth', map_location=device, weights_only=True
    )
    model1 = RES_CNN_MODEL()
    model1.load_state_dict(static_dict1)
    model1.to(device)

    process_bar = tqdm(range(epochs))
    winners = [0]*4
    win_cnt = 0

    for epoch in process_bar:
        winner = one_turn_game(model0, model1, model1, model1)
        if winner is not None:
            winners[winner] += 1
            win_cnt += 1
        process_bar.set_description(
            f'win: {winners[0]}, {winners[1]}, {winners[2]}, {winners[3]}')

    for i in range(4):
        print(f'玩家{i}赢了{winners[i]}次')

    print(f'win rate: {win_cnt/epochs}')
