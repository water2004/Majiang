from pathlib import Path

import numpy as np
import torch

from mahjong_ai.features import ACTION_DISCARD, build_action_state
from mahjong_ai.model import ActionValueNetwork, device
from mahjong_ai.rules import card_to_index

try:
    from PySide6 import QtCore
    from PySide6.QtCore import QFile, Qt
    from PySide6.QtUiTools import QUiLoader
    from PySide6.QtWidgets import QApplication, QLineEdit, QMainWindow, QPushButton
except ModuleNotFoundError as exc:
    if exc.name != "PySide6":
        raise
    QtCore = QFile = Qt = QUiLoader = QApplication = QLineEdit = QMainWindow = QPushButton = None


SUIT_FIELDS = [
    ("w", "wan"),
    ("l", "tiao"),
    ("o", "tong"),
]
HONOR_FIELDS = [
    ("e", "east"),
    ("s", "south"),
    ("w", "west"),
    ("n", "north"),
    ("z", "zhong"),
    ("f", "cai"),
    ("b", "bai"),
]


def sigmoid(value):
    return 1 / (1 + np.exp(-(value - 3.0) * 2.0))


if QMainWindow is None:

    class MainWindow:
        def __init__(self):
            _require_pyside6()

else:

    class MainWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.model = None
            self.load_ui()
            self.group_line_edits()

            self.check_button = self.ui.findChild(QPushButton, "check")
            self.load_model = self.ui.findChild(QPushButton, "load_model")
            self.model_path = self.ui.findChild(QLineEdit, "model_path")
            self.add_discard_edit = self.ui.findChild(QLineEdit, "add_discard_edit")
            self.add_discard_btn = self.ui.findChild(QPushButton, "add_discard_btn")
            self.add_hand_edit = self.ui.findChild(QLineEdit, "add_hand_edit")
            self.add_hand_btn = self.ui.findChild(QPushButton, "add_hand_btn")
            self.out_hand_edit = self.ui.findChild(QLineEdit, "out_hand_edit")
            self.out_hand_btn = self.ui.findChild(QPushButton, "out_hand_btn")

            self.load_model.clicked.connect(self.model_init)
            self.check_button.clicked.connect(self.check)
            self.add_discard_btn.clicked.connect(self.add_discard)
            self.add_hand_btn.clicked.connect(self.add_hand)
            self.out_hand_btn.clicked.connect(self.out_hand)

        def add_discard(self):
            self._change_tile_count("discard", self.add_discard_edit.text(), delta=1)

        def add_hand(self):
            self._change_tile_count("hand", self.add_hand_edit.text(), delta=1)

        def out_hand(self):
            self._change_tile_count("hand", self.out_hand_edit.text(), delta=-1)

        def model_init(self):
            self.model = ActionValueNetwork().to(device)
            path = Path(self.model_path.text())
            self.model.load_state_dict(torch.load(path, weights_only=True, map_location=device))
            self.model.eval()

        def load_ui(self):
            loader = QUiLoader()
            ui_path = Path(__file__).resolve().parent / "assets" / "display.ui"
            ui_file = QFile(str(ui_path))
            ui_file.open(QFile.ReadOnly)
            self.ui = loader.load(ui_file, self)
            ui_file.close()
            self.setCentralWidget(self.ui)

        def check(self):
            if self.model is None:
                self.model_init()

            hand_tiles = self._read_counts("hand")
            discard_tiles = self._read_counts("discard")
            actions = np.flatnonzero(hand_tiles > 0)
            self._clear_scores()

            if len(actions) == 0:
                return

            states = np.stack(
                [build_action_state(hand_tiles, discard_tiles, ACTION_DISCARD, int(action)) for action in actions]
            )
            input_tensor = torch.as_tensor(states, dtype=torch.float32, device=device)
            with torch.no_grad():
                values = self.model(input_tensor).detach().cpu().numpy().reshape(-1)

            for action, value in zip(actions, values):
                self._score_field(int(action)).setText(f"{sigmoid(float(value)):.5f}")

            self.update_colors()

        def update_colors(self):
            scored_fields = [field for field in self._score_fields() if field.text()]
            scores = [float(field.text()) for field in scored_fields]

            for field in scored_fields:
                field.setStyleSheet("color: black;")

            if not scores:
                return

            max_score = max(scores)
            for field, score in zip(scored_fields, scores):
                if max_score - score <= 0.01:
                    field.setStyleSheet("color: green;")

        def group_line_edits(self):
            for prefix in ("hand", "discard", "score"):
                for _, suit_name in SUIT_FIELDS:
                    setattr(
                        self,
                        f"{prefix}_{suit_name}",
                        [
                            self.ui.findChild(QLineEdit, f"{prefix}_{suit_name}{i}")
                            for i in range(1, 10)
                        ],
                    )

                for _, honor_name in HONOR_FIELDS:
                    setattr(
                        self,
                        f"{prefix}_{honor_name}",
                        self.ui.findChild(QLineEdit, f"{prefix}_{honor_name}"),
                    )

        def _change_tile_count(self, prefix, tile_text, delta):
            if not tile_text:
                return

            field = self._count_field(prefix, card_to_index(tile_text))
            next_value = max(0, self._field_int(field) + delta)
            field.setText(str(next_value) if next_value else "")

        def _read_counts(self, prefix):
            counts = np.zeros(34, dtype=np.float32)
            for tile_index in range(34):
                counts[tile_index] = self._field_int(self._count_field(prefix, tile_index))
            return counts

        def _clear_scores(self):
            for field in self._score_fields():
                field.setText("")
                field.setStyleSheet("color: black;")

        def _score_fields(self):
            return [self._score_field(tile_index) for tile_index in range(34)]

        def _count_field(self, prefix, tile_index):
            if tile_index < 9:
                return getattr(self, f"{prefix}_wan")[tile_index]
            if tile_index < 18:
                return getattr(self, f"{prefix}_tiao")[tile_index - 9]
            if tile_index < 27:
                return getattr(self, f"{prefix}_tong")[tile_index - 18]
            return getattr(self, f"{prefix}_{HONOR_FIELDS[tile_index - 27][1]}")

        def _score_field(self, tile_index):
            return self._count_field("score", tile_index)

        @staticmethod
        def _field_int(field):
            return int(field.text()) if field.text() else 0


def _require_pyside6():
    if QApplication is None:
        raise RuntimeError(
            "GUI requires PySide6. Install it with: "
            r".\.venv\Scripts\python.exe -m pip install PySide6"
        )


def main():
    _require_pyside6()
    QtCore.QCoreApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
    app = QApplication([])
    window = MainWindow()
    window.show()
    app.exec()


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
