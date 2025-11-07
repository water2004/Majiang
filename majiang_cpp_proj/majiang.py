import numpy as np

orphans_idx = np.array(
    [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33])


def check_win(tiles):
    """检查是否胡牌的通用函数"""
    # 排除所有杠牌
    tiles[tiles == 4] = 0

    def _is_complete(t):
        if np.all(t == 0):
            return True

        # 检查刻子
        for i in range(len(t)):
            if t[i] >= 3:
                t[i] -= 3
                if _is_complete(t):
                    return True
                t[i] += 3

        # 检查顺子
        for i in range(len(t) - 2):
            if (i < 7 or (i >= 9 and i < 16) or (i >= 18 and i < 25)):
                if t[i] > 0 and t[i+1] > 0 and t[i+2] > 0:
                    t[i] -= 1
                    t[i+1] -= 1
                    t[i+2] -= 1
                    if _is_complete(t):
                        return True
                    t[i] += 1
                    t[i+1] += 1
                    t[i+2] += 1
        return False

    def _is_seven_pairs(t):
        # 增加对14张牌和每对仅2张的检查
        # if sum(t) != 14:
        if np.sum(t) != 14:
            return False
        return np.sum(1 for x in t if x == 2) == 7

    def _is_thirteen_orphans(t):
        # 13张么九加任意1张相同么九构成14张
        # orphans_idx = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33]
        # if sum(t) != 14:
        if np.sum(t) != 14:
            return False
        # 所有么九牌至少一张
        # for idx in orphans_idx:
        #     if t[idx] == 0:
        #         return False
        if any(t[idx] == 0 for idx in orphans_idx):
            return False
        # 仅允许其中一个么九有两张
        # count_two = sum(1 for idx in orphans_idx if t[idx] == 2)
        count_two = np.sum(1 for idx in orphans_idx if t[idx] == 2)
        # 若超过一个么九出现两张或更多则不是十三么九
        if count_two != 1:
            return False
        # 确保其余么九都是1张
        if any(t[idx] > 2 for idx in orphans_idx):
            return False
        return True

    tiles = tiles.copy()

    # 检查特殊牌型
    if _is_seven_pairs(tiles) or _is_thirteen_orphans(tiles):
        return True

    # 检查普通牌型
    for i in range(len(tiles)):
        if tiles[i] >= 2:
            tiles[i] -= 2
            if _is_complete(tiles):
                return True
            tiles[i] += 2

    return False


def count_waiting_tiles(hand):
    """计算听牌数"""
    count = 0
    hand_array = np.array(hand)

    # 只检查可能的牌
    possible_tiles = [i for i, count in enumerate(hand_array) if count < 4]

    for i in range(34):
        if hand_array[i] > 0:
            hand_array[i] -= 1
            for j in possible_tiles:
                hand_array[j] += 1
                if check_win(hand_array):
                    count += 1
                hand_array[j] -= 1
            hand_array[i] += 1

    return count


def evaluate_hand(hand):
    """评估手牌分数"""
    score = 0

    # 检查对子
    # pairs = sum(1 for x in hand if x == 2) * 2
    pairs = 0
    for x in hand:
        if x == 2:
            pairs += 1
    score += pairs * 1.5

    # 检查刻子
    # kezi = sum(1 for x in hand if x >= 3) * 3
    kezi = 0
    for x in hand:
        if x >= 3:
            kezi += 1
    score += kezi * 3

    # 检查顺子
    for start in [0, 9, 18]:
        for i in range(start, start + 7):
            if i < len(hand)-2:
                if hand[i] > 0 and hand[i+1] > 0 and hand[i+2] > 0:
                    score += 2.5

    # 检查将要形成的牌型
    for i in range(len(hand)):
        if hand[i] == 2:
            score += 1
        if i < len(hand)-2:
            if (i < 9 or (i >= 9 and i < 18) or (i >= 18 and i < 27)):
                if hand[i] > 0 and hand[i+1] > 0:
                    score += 0.5
                if hand[i] > 0 and hand[i+2] > 0:
                    score += 0.3

    return score


def is_near_win(hand):
    """检查是否接近胡牌"""
    # pairs = sum(1 for x in hand if x == 2)
    pairs = 0
    for x in hand:
        if x == 2:
            pairs += 1
    if pairs >= 5:
        return True

    sequences = 0
    for i in range(27):
        if i % 9 <= 6:
            if hand[i] > 0 and hand[i+1] > 0 and hand[i+2] > 0:
                sequences += 1

    # triplets = sum(1 for x in hand if x >= 3)
    triplets = 0
    for x in hand:
        if x >= 3:
            triplets += 1

    return sequences + triplets >= 3


def compute_reward(state, action, next_state, done, win):
    """计算奖励"""
    reward = 0
    hand = state[:34]
    next_hand = next_state[:34] if next_state is not None else None

    if win:
        return 1000
    elif done:
        reward -= 50

    if next_hand is not None:
        old_waiting = count_waiting_tiles(hand)
        new_waiting = count_waiting_tiles(next_hand)
        waiting_change = new_waiting - old_waiting

        if waiting_change > 0:
            reward += waiting_change * 2
        elif waiting_change < 0:
            reward -= abs(waiting_change) * 1

        pattern_score = evaluate_hand(next_hand)
        reward += pattern_score * 1

        if is_near_win(next_hand):
            reward += 100

    return reward

# 计算动作价值


def compute_reward(state, action, next_state):
    """计算奖励"""
    reward = 0
    hand = state[:34]
    next_hand = next_state[:34] if next_state is not None else None

    if next_hand is not None:
        old_waiting = count_waiting_tiles(hand)
        new_waiting = count_waiting_tiles(next_hand)
        waiting_change = new_waiting - old_waiting

        if waiting_change > 0:
            reward += waiting_change * 2
        elif waiting_change < 0:
            reward -= abs(waiting_change) * 1

        pattern_score = evaluate_hand(next_hand)
        reward += pattern_score * 1

        if is_near_win(next_hand):
            reward += 100

    return reward


if __name__ == "__main__":
    print(check_win(np.zeros(34)))
