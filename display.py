from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QLineEdit,
    QPushButton,
)
from PySide6.QtUiTools import QUiLoader
from PySide6.QtCore import QFile, Qt
from PySide6 import QtCore
from torch import nn
import torch
import torch.nn.functional as F
import numpy as np
from model import RES_CNN_MODEL, device
from game import card_to_index, index_to_card


def sigmoid(x):
    # 将原始值平移并放大，使得差异更明显
    # 平移到0附近，然后乘以缩放因子
    scale = 2.0  # 可以调整这个值来改变差异程度
    shifted_x = (x - 3.0) * scale  # 假设原始值集中在3附近，将其平移到0附近
    return 1 / (1 + np.exp(-shifted_x))


class MainWindow(QMainWindow):
    def __init__(self):
        super(MainWindow, self).__init__()
        self.load_ui()
        self.group_line_edits()
        self.check_button = self.ui.findChild(QPushButton, "check")
        self.load_model = self.ui.findChild(QPushButton, "load_model")
        self.load_model.clicked.connect(self.model_init)
        self.model_path = self.ui.findChild(QLineEdit, "model_path")
        self.check_button.clicked.connect(self.check)
        self.add_discard_edit = self.ui.findChild(QLineEdit, "add_discard_edit")
        self.add_discard_btn = self.ui.findChild(QPushButton, "add_discard_btn")
        self.add_hand_edit = self.ui.findChild(QLineEdit, "add_hand_edit")
        self.add_hand_btn = self.ui.findChild(QPushButton, "add_hand_btn")
        self.out_hand_edit = self.ui.findChild(QLineEdit, "out_hand_edit")
        self.out_hand_btn = self.ui.findChild(QPushButton, "out_hand_btn")
        self.add_discard_btn.clicked.connect(self.add_discard)
        self.add_hand_btn.clicked.connect(self.add_hand)
        self.out_hand_btn.clicked.connect(self.out_hand)

    def add_discard(self):
        # 添加弃牌
        discard = self.add_discard_edit.text()
        card_index = card_to_index(discard)
        if card_index in range(0, 9):
            wan_num = (
                0
                if self.discard_wan[card_index].text() == ""
                else int(self.discard_wan[card_index].text())
            )
            wan_num += 1
            self.discard_wan[card_index].setText(str(wan_num))
        elif card_index in range(9, 18):
            tiao_num = (
                0
                if self.discard_tiao[card_index - 9].text() == ""
                else int(self.discard_tiao[card_index - 9].text())
            )
            tiao_num += 1
            self.discard_tiao[card_index - 9].setText(str(tiao_num))
        elif card_index in range(18, 27):
            tong_num = (
                0
                if self.discard_tong[card_index - 18].text() == ""
                else int(self.discard_tong[card_index - 18].text())
            )
            tong_num += 1
            self.discard_tong[card_index - 18].setText(str(tong_num))
        elif card_index == 27:
            east_num = (
                0 if self.discard_east.text() == "" else int(self.discard_east.text())
            )
            east_num += 1
            self.discard_east.setText(str(east_num))
        elif card_index == 28:
            west_num = (
                0 if self.discard_west.text() == "" else int(self.discard_west.text())
            )
            west_num += 1
            self.discard_west.setText(str(west_num))
        elif card_index == 29:
            south_num = (
                0 if self.discard_south.text() == "" else int(self.discard_south.text())
            )
            south_num += 1
            self.discard_south.setText(str(south_num))
        elif card_index == 30:
            north_num = (
                0 if self.discard_north.text() == "" else int(self.discard_north.text())
            )
            north_num += 1
            self.discard_north.setText(str(north_num))
        elif card_index == 31:
            zhong_num = (
                0 if self.discard_zhong.text() == "" else int(self.discard_zhong.text())
            )
            zhong_num += 1
            self.discard_zhong.setText(str(zhong_num))
        elif card_index == 32:
            cai_num = (
                0 if self.discard_cai.text() == "" else int(self.discard_cai.text())
            )
            cai_num += 1
            self.discard_cai.setText(str(cai_num))
        elif card_index == 33:
            bai_num = (
                0 if self.discard_bai.text() == "" else int(self.discard_bai.text())
            )
            bai_num += 1
            self.discard_bai.setText(str(bai_num))

    def add_hand(self):
        # 添加手牌
        hand = self.add_hand_edit.text()
        card_index = card_to_index(hand)
        if card_index in range(0, 9):
            wan_num = (
                0
                if self.hand_wan[card_index].text() == ""
                else int(self.hand_wan[card_index].text())
            )
            wan_num += 1
            self.hand_wan[card_index].setText(str(wan_num))
        elif card_index in range(9, 18):
            tiao_num = (
                0
                if self.hand_tiao[card_index - 9].text() == ""
                else int(self.hand_tiao[card_index - 9].text())
            )
            tiao_num += 1
            self.hand_tiao[card_index - 9].setText(str(tiao_num))
        elif card_index in range(18, 27):
            tong_num = (
                0
                if self.hand_tong[card_index - 18].text() == ""
                else int(self.hand_tong[card_index - 18].text())
            )
            tong_num += 1
            self.hand_tong[card_index - 18].setText(str(tong_num))
        elif card_index == 27:
            east_num = 0 if self.hand_east.text() == "" else int(self.hand_east.text())
            east_num += 1
            self.hand_east.setText(str(east_num))
        elif card_index == 28:
            west_num = 0 if self.hand_west.text() == "" else int(self.hand_west.text())
            west_num += 1
            self.hand_west.setText(str(west_num))
        elif card_index == 29:
            south_num = (
                0 if self.hand_south.text() == "" else int(self.hand_south.text())
            )
            south_num += 1
            self.hand_south.setText(str(south_num))
        elif card_index == 30:
            north_num = (
                0 if self.hand_north.text() == "" else int(self.hand_north.text())
            )
            north_num += 1
            self.hand_north.setText(str(north_num))
        elif card_index == 31:
            zhong_num = (
                0 if self.hand_zhong.text() == "" else int(self.hand_zhong.text())
            )
            zhong_num += 1
            self.hand_zhong.setText(str(zhong_num))
        elif card_index == 32:
            cai_num = 0 if self.hand_cai.text() == "" else int(self.hand_cai.text())
            cai_num += 1
            self.hand_cai.setText(str(cai_num))
        elif card_index == 33:
            bai_num = 0 if self.hand_bai.text() == "" else int(self.hand_bai.text())
            bai_num += 1
            self.hand_bai.setText(str(bai_num))

    def out_hand(self):
        # 出牌
        hand = self.out_hand_edit.text()
        card_index = card_to_index(hand)
        if card_index in range(0, 9):
            wan_num = (
                0
                if self.hand_wan[card_index].text() == ""
                else int(self.hand_wan[card_index].text())
            )
            wan_num -= 1
            self.hand_wan[card_index].setText(str(wan_num))
        elif card_index in range(9, 18):
            tiao_num = (
                0
                if self.hand_tiao[card_index - 9].text() == ""
                else int(self.hand_tiao[card_index - 9].text())
            )
            tiao_num -= 1
            self.hand_tiao[card_index - 9].setText(str(tiao_num))
        elif card_index in range(18, 27):
            tong_num = (
                0
                if self.hand_tong[card_index - 18].text() == ""
                else int(self.hand_tong[card_index - 18].text())
            )
            tong_num -= 1
            self.hand_tong[card_index - 18].setText(str(tong_num))
        elif card_index == 27:
            east_num = 0 if self.hand_east.text() == "" else int(self.hand_east.text())
            east_num -= 1
            self.hand_east.setText(str(east_num))
        elif card_index == 28:
            west_num = 0 if self.hand_west.text() == "" else int(self.hand_west.text())
            west_num -= 1
            self.hand_west.setText(str(west_num))
        elif card_index == 29:
            south_num = (
                0 if self.hand_south.text() == "" else int(self.hand_south.text())
            )
            south_num -= 1
            self.hand_south.setText(str(south_num))
        elif card_index == 30:
            north_num = (
                0 if self.hand_north.text() == "" else int(self.hand_north.text())
            )
            north_num -= 1
            self.hand_north.setText(str(north_num))
        elif card_index == 31:
            zhong_num = (
                0 if self.hand_zhong.text() == "" else int(self.hand_zhong.text())
            )
            zhong_num -= 1
            self.hand_zhong.setText(str(zhong_num))
        elif card_index == 32:
            cai_num = 0 if self.hand_cai.text() == "" else int(self.hand_cai.text())
            cai_num -= 1
            self.hand_cai.setText(str(cai_num))
        elif card_index == 33:
            bai_num = 0 if self.hand_bai.text() == "" else int(self.hand_bai.text())
            bai_num -= 1
            self.hand_bai.setText(str(bai_num))

    def model_init(self):
        self.model = RES_CNN_MODEL().to(device)
        path = self.model_path.text()
        self.model.load_state_dict(
            torch.load(path, weights_only=True, map_location=device)
        )
        self.model.eval()

    def load_ui(self):
        loader = QUiLoader()
        ui_file = QFile("display.ui")
        ui_file.open(QFile.ReadOnly)
        self.ui = loader.load(ui_file, self)
        ui_file.close()
        self.setCentralWidget(self.ui)

    def check(self):
        # 拼成态矢量
        count = np.zeros(69)
        # 先是手牌再是弃牌，第一个是动作暂时留空，后面是手牌和弃牌
        # 34种牌
        # wan_str = ["w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8", "w9"]
        # tiao_str = ["l1", "l2", "l3", "l4", "l5", "l6", "l7", "l8", "l9"]
        # tong_str = ["o1", "o2", "o3", "o4", "o5", "o6", "o7", "o8", "o9"]
        # feng_str = ["e", "s", "w", "n"]
        # jian_str = ["z", "f", "b"]
        # 手牌下标范围0-33
        hand_tiles = np.zeros(34)
        for i in range(9):
            hand_tiles[i] = (
                int(self.hand_wan[i].text()) if self.hand_wan[i].text() else 0
            )
            hand_tiles[i + 9] = (
                int(self.hand_tiao[i].text()) if self.hand_tiao[i].text() else 0
            )
            hand_tiles[i + 18] = (
                int(self.hand_tong[i].text()) if self.hand_tong[i].text() else 0
            )
        hand_tiles[27] = int(self.hand_east.text()) if self.hand_east.text() else 0
        hand_tiles[28] = int(self.hand_west.text()) if self.hand_west.text() else 0
        hand_tiles[29] = int(self.hand_south.text()) if self.hand_south.text() else 0
        hand_tiles[30] = int(self.hand_north.text()) if self.hand_north.text() else 0
        hand_tiles[31] = int(self.hand_zhong.text()) if self.hand_zhong.text() else 0
        hand_tiles[32] = int(self.hand_cai.text()) if self.hand_cai.text() else 0
        hand_tiles[33] = int(self.hand_bai.text()) if self.hand_bai.text() else 0

        # 弃牌下标范围0-33
        discard_tiles = np.zeros(34)
        for i in range(9):
            discard_tiles[i] = (
                int(self.discard_wan[i].text()) if self.discard_wan[i].text() else 0
            )
            discard_tiles[i + 9] = (
                int(self.discard_tiao[i].text()) if self.discard_tiao[i].text() else 0
            )
            discard_tiles[i + 18] = (
                int(self.discard_tong[i].text()) if self.discard_tong[i].text() else 0
            )
        discard_tiles[27] = (
            int(self.discard_east.text()) if self.discard_east.text() else 0
        )
        discard_tiles[28] = (
            int(self.discard_west.text()) if self.discard_west.text() else 0
        )
        discard_tiles[29] = (
            int(self.discard_south.text()) if self.discard_south.text() else 0
        )
        discard_tiles[30] = (
            int(self.discard_north.text()) if self.discard_north.text() else 0
        )
        discard_tiles[31] = (
            int(self.discard_zhong.text()) if self.discard_zhong.text() else 0
        )
        discard_tiles[32] = (
            int(self.discard_cai.text()) if self.discard_cai.text() else 0
        )
        discard_tiles[33] = (
            int(self.discard_bai.text()) if self.discard_bai.text() else 0
        )

        # 枚举每个可能动作
        # 枚举万
        for i in range(9):
            if hand_tiles[i] <= 0:
                # 如果手牌中没有这张牌，删除评分并跳过
                self.score_wan[i].setText("")
                continue
            # 动作
            action = card_to_index(f"w{i+1}")
            count = np.concatenate([[action], hand_tiles, discard_tiles])
            count = torch.tensor(count, dtype=torch.float32).unsqueeze(0).to(device)
            value = self.model(count)
            # 更新ui分数
            self.score_wan[i].setText(f"{sigmoid(value.item()):.5f}")  # 使用 sigmoid

        # 枚举条
        for i in range(9):
            if hand_tiles[i + 9] <= 0:
                # 如果手牌中没有这张牌，删除评分并跳过
                self.score_tiao[i].setText("")
                continue
            action = card_to_index(f"l{i+1}")
            count = np.concatenate([[action], hand_tiles, discard_tiles])
            count = torch.tensor(count, dtype=torch.float32).unsqueeze(0).to(device)
            value = self.model(count)
            self.score_tiao[i].setText(f"{sigmoid(value.item()):.5f}")  # 使用 sigmoid

        # 枚举筒
        for i in range(9):
            if hand_tiles[i + 18] <= 0:
                # 如果手牌中没有这张牌，删除评分并跳过
                self.score_tong[i].setText("")
                continue
            action = card_to_index(f"o{i+1}")
            count = np.concatenate([[action], hand_tiles, discard_tiles])
            count = torch.tensor(count, dtype=torch.float32).unsqueeze(0).to(device)
            value = self.model(count)
            self.score_tong[i].setText(f"{sigmoid(value.item()):.5f}")  # 使用 sigmoid

        # 枚举风
        if hand_tiles[27] > 0:
            action = card_to_index("e")
            count = np.concatenate([[action], hand_tiles, discard_tiles])
            count = torch.tensor(count, dtype=torch.float32).unsqueeze(0).to(device)
            value = self.model(count)
            self.score_east.setText(f"{sigmoid(value.item()):.5f}")  # 使用 sigmoid
        else:
            self.score_east.setText("")
        if hand_tiles[28] > 0:
            action = card_to_index("s")
            count = np.concatenate([[action], hand_tiles, discard_tiles])
            count = torch.tensor(count, dtype=torch.float32).unsqueeze(0).to(device)
            value = self.model(count)
            self.score_west.setText(f"{sigmoid(value.item()):.5f}")  # 使用 sigmoid
        else:
            self.score_west.setText("")
        if hand_tiles[29] > 0:
            action = card_to_index("w")
            count = np.concatenate([[action], hand_tiles, discard_tiles])
            count = torch.tensor(count, dtype=torch.float32).unsqueeze(0).to(device)
            value = self.model(count)
            self.score_south.setText(f"{sigmoid(value.item()):.5f}")  # 使用 sigmoid
        else:
            self.score_south.setText("")
        if hand_tiles[30] > 0:
            action = card_to_index("n")
            count = np.concatenate([[action], hand_tiles, discard_tiles])
            count = torch.tensor(count, dtype=torch.float32).unsqueeze(0).to(device)
            value = self.model(count)
            self.score_north.setText(f"{sigmoid(value.item()):.5f}")  # 使用 sigmoid
        else:
            self.score_north.setText("")
        # 枚举箭
        if hand_tiles[31] > 0:
            action = card_to_index("z")
            count = np.concatenate([[action], hand_tiles, discard_tiles])
            count = torch.tensor(count, dtype=torch.float32).unsqueeze(0).to(device)
            value = self.model(count)
            self.score_zhong.setText(f"{sigmoid(value.item()):.5f}")  # 使用 sigmoid
        else:
            self.score_zhong.setText("")
        if hand_tiles[32] > 0:
            action = card_to_index("f")
            count = np.concatenate([[action], hand_tiles, discard_tiles])
            count = torch.tensor(count, dtype=torch.float32).unsqueeze(0).to(device)
            value = self.model(count)
            self.score_cai.setText(f"{sigmoid(value.item()):.5f}")  # 使用 sigmoid
        else:
            self.score_cai.setText("")
        if hand_tiles[33] > 0:
            action = card_to_index("b")
            count = np.concatenate([[action], hand_tiles, discard_tiles])
            count = torch.tensor(count, dtype=torch.float32).unsqueeze(0).to(device)
            value = self.model(count)
            self.score_bai.setText(f"{sigmoid(value.item()):.5f}")  # 使用 sigmoid
        else:
            self.score_bai.setText("")

        # 在所有评分计算完成后调用更新颜色的函数
        self.update_colors()

    def update_colors(self):
        # 收集所有有效的分数和对应的文本框
        scores = []
        score_boxes = []

        # 收集所有万条筒的分数框
        for boxes in [self.score_wan, self.score_tiao, self.score_tong]:
            for box in boxes:
                if box.text():  # 只收集有内容的文本框
                    scores.append(float(box.text()))
                    score_boxes.append(box)

        # 收集风和箭牌的分数框
        for box in [
            self.score_east,
            self.score_south,
            self.score_west,
            self.score_north,
            self.score_zhong,
            self.score_cai,
            self.score_bai,
        ]:
            if box.text():  # 只收集有内容的文本框
                scores.append(float(box.text()))
                score_boxes.append(box)

        # 先将所有文本框设置为黑色
        for box in score_boxes:
            box.setStyleSheet("color: black;")

        # 如果有分数，找出最高分并标记差距在0.01以内的为绿色
        if scores:
            max_score = max(scores)
            for i, score in enumerate(scores):
                if max_score - score <= 0.01:  # 如果与最高分差距在0.1以内
                    score_boxes[i].setStyleSheet("color: green;")

    def group_line_edits(self):
        self.discard_wan = [
            self.ui.findChild(QLineEdit, f"discard_wan{i}") for i in range(1, 10)
        ]
        self.discard_tiao = [
            self.ui.findChild(QLineEdit, f"discard_tiao{i}") for i in range(1, 10)
        ]
        self.discard_tong = [
            self.ui.findChild(QLineEdit, f"discard_tong{i}") for i in range(1, 10)
        ]
        self.discard_east = self.ui.findChild(QLineEdit, "discard_east")
        self.discard_west = self.ui.findChild(QLineEdit, "discard_west")
        self.discard_south = self.ui.findChild(QLineEdit, "discard_south")
        self.discard_north = self.ui.findChild(QLineEdit, "discard_north")
        self.discard_zhong = self.ui.findChild(QLineEdit, "discard_zhong")
        self.discard_cai = self.ui.findChild(QLineEdit, "discard_cai")
        self.discard_bai = self.ui.findChild(QLineEdit, "discard_bai")

        self.hand_wan = [
            self.ui.findChild(QLineEdit, f"hand_wan{i}") for i in range(1, 10)
        ]
        self.hand_tiao = [
            self.ui.findChild(QLineEdit, f"hand_tiao{i}") for i in range(1, 10)
        ]
        self.hand_tong = [
            self.ui.findChild(QLineEdit, f"hand_tong{i}") for i in range(1, 10)
        ]
        self.hand_east = self.ui.findChild(QLineEdit, "hand_east")
        self.hand_west = self.ui.findChild(QLineEdit, "hand_west")
        self.hand_south = self.ui.findChild(QLineEdit, "hand_south")
        self.hand_north = self.ui.findChild(QLineEdit, "hand_north")
        self.hand_zhong = self.ui.findChild(QLineEdit, "hand_zhong")
        self.hand_cai = self.ui.findChild(QLineEdit, "hand_cai")
        self.hand_bai = self.ui.findChild(QLineEdit, "hand_bai")

        self.score_wan = [
            self.ui.findChild(QLineEdit, f"score_wan{i}") for i in range(1, 10)
        ]
        self.score_tiao = [
            self.ui.findChild(QLineEdit, f"score_tiao{i}") for i in range(1, 10)
        ]
        self.score_tong = [
            self.ui.findChild(QLineEdit, f"score_tong{i}") for i in range(1, 10)
        ]
        self.score_east = self.ui.findChild(QLineEdit, "score_east")
        self.score_west = self.ui.findChild(QLineEdit, "score_west")
        self.score_south = self.ui.findChild(QLineEdit, "score_south")
        self.score_north = self.ui.findChild(QLineEdit, "score_north")
        self.score_zhong = self.ui.findChild(QLineEdit, "score_zhong")
        self.score_cai = self.ui.findChild(QLineEdit, "score_cai")
        self.score_bai = self.ui.findChild(QLineEdit, "score_bai")


if __name__ == "__main__":
    QtCore.QCoreApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
    app = QApplication([])
    window = MainWindow()
    window.show()
    app.exec()
