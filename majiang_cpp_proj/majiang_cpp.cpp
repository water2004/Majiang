#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <vector>
#include <numeric>
#include <algorithm>

namespace py = pybind11;

const std::vector<int> orphans_idx = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33};

bool is_complete(std::vector<int> &t)
{
    if (std::all_of(t.begin(), t.end(), [](int i)
                    { return i == 0; }))
        return true;

    // 检查刻子
    for (size_t i = 0; i < t.size(); ++i)
    {
        if (t[i] >= 3)
        {
            t[i] -= 3;
            if (is_complete(t))
            {
                return true;
            }
            t[i] += 3;
        }
    }

    // 检查顺子
    for (size_t i = 0; i < t.size() - 2; ++i)
    {
        if ((i < 7) || (i >= 9 && i < 16) || (i >= 18 && i < 25))
        {
            if (t[i] > 0 && t[i + 1] > 0 && t[i + 2] > 0)
            {
                t[i] -= 1;
                t[i + 1] -= 1;
                t[i + 2] -= 1;
                if (is_complete(t))
                {
                    return true;
                }
                t[i] += 1;
                t[i + 1] += 1;
                t[i + 2] += 1;
            }
        }
    }
    return false;
}

bool is_seven_pairs(const std::vector<int> &t)
{
    if (std::accumulate(t.begin(), t.end(), 0) != 14)
        return false;

    return std::count_if(t.begin(), t.end(), [](int x)
                         { return x == 2; }) == 7;
}

bool is_thirteen_orphans(const std::vector<int> &t)
{
    if (std::accumulate(t.begin(), t.end(), 0) != 14)
        return false;

    for (int idx : orphans_idx)
    {
        if (t[idx] == 0)
            return false;
    }

    int count_two = std::count_if(orphans_idx.begin(), orphans_idx.end(),
                                  [&t](int idx)
                                  { return t[idx] == 2; });

    if (count_two != 1)
        return false;

    for (int idx : orphans_idx)
    {
        if (t[idx] > 2)
            return false;
    }

    return true;
}

bool check_win(py::array_t<int> tiles_array)
{
    auto tiles_buf = tiles_array.request();
    int *tiles_ptr = static_cast<int *>(tiles_buf.ptr);
    std::vector<int> tiles(tiles_ptr, tiles_ptr + 34);

    // 排除所有杠牌
    for (int &tile : tiles)
    {
        if (tile == 4)
            tile = 0;
    }

    // 检查特殊牌型
    if (is_seven_pairs(tiles) || is_thirteen_orphans(tiles))
        return true;

    // 检查普通牌型
    for (size_t i = 0; i < tiles.size(); ++i)
    {
        if (tiles[i] >= 2)
        {
            tiles[i] -= 2;
            if (is_complete(tiles))
            {
                return true;
            }
            tiles[i] += 2;
        }
    }

    return false;
}

int count_waiting_tiles(py::array_t<int> hand_array)
{
    auto buf = hand_array.request();
    std::vector<int> hand(static_cast<int *>(buf.ptr), static_cast<int *>(buf.ptr) + 34);
    int count = 0;

    // 获取可能的牌
    std::vector<int> possible_tiles;
    for (int i = 0; i < 34; ++i)
    {
        if (hand[i] < 4)
        {
            possible_tiles.push_back(i);
        }
    }

    for (int i = 0; i < 34; ++i)
    {
        if (hand[i] > 0)
        {
            hand[i]--;
            for (int j : possible_tiles)
            {
                hand[j]++;
                if (check_win(py::array_t<int>(34, hand.data())))
                {
                    count++;
                }
                hand[j]--;
            }
            hand[i]++;
        }
    }
    return count;
}

double evaluate_hand(py::array_t<int> hand_array)
{
    auto buf = hand_array.request();
    std::vector<int> hand(static_cast<int *>(buf.ptr), static_cast<int *>(buf.ptr) + 34);
    double score = 0.0;

    // 检查对子
    int pairs = std::count_if(hand.begin(), hand.end(),
                              [](int x)
                              { return x == 2; });
    score += pairs * 0.1;

    // 检查刻子
    int kezi = std::count_if(hand.begin(), hand.end(),
                             [](int x)
                             { return x >= 3; });
    score += kezi * 0.3;

    // 检查顺子
    for (int start : {0, 9, 18})
    {
        for (int i = start; i < start + 7; ++i)
        {
            if (i < hand.size() - 2)
            {
                if (hand[i] > 0 && hand[i + 1] > 0 && hand[i + 2] > 0)
                {
                    score += 0.2;
                }
            }
        }
    }

    // 检查将要形成的牌型
    for (size_t i = 0; i < hand.size(); ++i)
    {
        if (hand[i] == 2)
        {
            score += 1;
        }
        if (i < hand.size() - 2)
        {
            if (i < 9 || (i >= 9 && i < 18) || (i >= 18 && i < 27))
            {
                if (hand[i] > 0 && hand[i + 1] > 0)
                {
                    score += 0.05;
                }
                if (hand[i] > 0 && hand[i + 2] > 0)
                {
                    score += 0.02;
                }
            }
        }
    }
    return score;
}

bool is_near_win(py::array_t<int> hand_array)
{
    auto buf = hand_array.request();
    std::vector<int> hand(static_cast<int *>(buf.ptr), static_cast<int *>(buf.ptr) + 34);

    // 检查对子
    int pairs = std::count_if(hand.begin(), hand.end(),
                              [](int x)
                              { return x == 2; });
    if (pairs >= 5)
    {
        return true;
    }

    // 检查顺子
    int sequences = 0;
    for (int i = 0; i < 27; ++i)
    {
        if (i % 9 <= 6)
        {
            if (hand[i] > 0 && hand[i + 1] > 0 && hand[i + 2] > 0)
            {
                sequences++;
            }
        }
    }

    // 检查刻子
    int triplets = std::count_if(hand.begin(), hand.end(),
                                 [](int x)
                                 { return x >= 3; });

    return sequences + triplets >= 3;
}

double compute_reward(py::array_t<int> state, const std::string &action,
                      py::array_t<int> next_state)
{
    double reward = 0.0;

    if (!next_state.is_none())
    {
        int old_waiting = count_waiting_tiles(state);
        int new_waiting = count_waiting_tiles(next_state);
        int waiting_change = new_waiting - old_waiting;

        if (waiting_change > 0)
        {
            reward += waiting_change * 0.5;
        }
        else if (waiting_change < 0)
        {
            reward -= std::abs(waiting_change) * 0.5;
        }

        double pattern_score = evaluate_hand(next_state);
        reward += pattern_score * 1.0;

        if (is_near_win(next_state))
        {
            reward += 0.5;
        }
    }

    return reward;
}

std::string index_to_card(int index)
{
    if (index < 9)
    {
        return "w" + std::to_string(index + 1);
    }
    else if (index < 18)
    {
        return "l" + std::to_string(index - 8);
    }
    else if (index < 27)
    {
        return "o" + std::to_string(index - 17);
    }
    else
    {
        switch (index)
        {
        case 27:
            return "e";
        case 28:
            return "s";
        case 29:
            return "w";
        case 30:
            return "n";
        case 31:
            return "z";
        case 32:
            return "f";
        case 33:
            return "b";
        default:
            throw std::invalid_argument("Invalid index");
        }
    }
}

int card_to_index(const std::string &card)
{
    if (card.length() != 1 && card.length() != 2)
    {
        throw std::invalid_argument("Invalid card format");
    }

    if (card == "e")
        return 27;
    if (card == "s")
        return 28;
    if (card == "w")
        return 29;
    if (card == "n")
        return 30;
    if (card == "z")
        return 31;
    if (card == "f")
        return 32;
    if (card == "b")
        return 33;

    if (card.length() == 2)
    {
        int number = card[1] - '1';
        switch (card[0])
        {
        case 'w':
            return number;
        case 'l':
            return number + 9;
        case 'o':
            return number + 18;
        default:
            throw std::invalid_argument("Invalid card type");
        }
    }

    throw std::invalid_argument("Invalid card format");
}

PYBIND11_MODULE(majiang_cpp, m)
{
    m.doc() = "Majiang winning hand checker";
    m.def("check_win", &check_win, "Check if the hand is winning",
          py::arg("tiles").noconvert(false)); // 移除noconvert()允许自动类型转换
    m.def("count_waiting_tiles", &count_waiting_tiles, "Count waiting tiles",
          py::arg("hand").noconvert(false));
    m.def("evaluate_hand", &evaluate_hand, "Evaluate hand score",
          py::arg("hand").noconvert(false));
    m.def("is_near_win", &is_near_win, "Check if hand is near winning",
          py::arg("hand").noconvert(false));
    m.def("compute_reward", &compute_reward, "Compute reward for action",
          py::arg("state").noconvert(false),
          py::arg("action"), // 移除noconvert以允许字符串转换
          py::arg("next_state").noconvert(false));
    m.def("index_to_card", &index_to_card, "Convert index to card representation",
          py::arg("index"));
    m.def("card_to_index", &card_to_index, "Convert card representation to index",
          py::arg("card"));
}
