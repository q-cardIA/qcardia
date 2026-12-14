"""Double-click actions (focus, reset) are remappable bindings. Runs without a display."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from qcardia_viewer.utils import bindings
from qcardia_viewer.view.controls_dialog import ControlsDialog
from qcardia_viewer.view.custom_graphics_view import CustomQGraphicsView
from qcardia_viewer.view.theme import apply_theme


@pytest.fixture
def panel():
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    original = bindings.current()
    bindings._current.update(bindings.PRESETS[bindings.DEFAULT_PRESET])
    panel = CustomQGraphicsView()
    panel.setEnabled(True)
    panel.resize(200, 100)
    panel.show()
    panel.update_slice_view(np.zeros((20, 40), np.uint8))
    app.processEvents()
    yield panel
    bindings._current.clear()
    bindings._current.update(original)


def test_default_double_clicks(panel):
    assert bindings.current()["reset"] == "RightDoubleClick"
    assert bindings.current()["focus"] == "LeftDoubleClick"
    assert bindings.label("Ctrl+RightDoubleClick") == "Ctrl + right-double-click"


def _double_click(panel, button):
    pos = QPoint(50, 50)
    QTest.mousePress(panel.viewport(), button, Qt.NoModifier, pos)  # a real double-click starts with a press
    QTest.mouseRelease(panel.viewport(), button, Qt.NoModifier, pos)
    QTest.mouseDClick(panel.viewport(), button, Qt.NoModifier, pos)


def test_double_click_runs_the_bound_action(panel):
    seen = []
    panel.action_requested.connect(lambda a, n: seen.append(a))
    _double_click(panel, Qt.RightButton)
    assert "reset" in seen
    seen.clear()
    bindings._current["reset"] = "MiddleDoubleClick"
    _double_click(panel, Qt.RightButton)
    assert "reset" not in seen
    _double_click(panel, Qt.MiddleButton)
    assert "reset" in seen


def test_dialog_captures_a_double_click(panel):
    dialog = ControlsDialog()
    button = dialog._buttons["reset"]
    button._start()
    QTest.mouseClick(button, Qt.MiddleButton)  # a single click does not set it
    assert button._capturing
    QTest.mouseDClick(button, Qt.MiddleButton, Qt.ControlModifier)
    assert dialog._bindings["reset"] == "Ctrl+MiddleDoubleClick"


def test_an_old_saved_key_for_a_double_click_action_gives_way():
    assert bindings._usable("reset", "R", "RightDoubleClick") == "RightDoubleClick"
    assert bindings._usable("reset", "Ctrl+LeftDoubleClick", "RightDoubleClick") == "Ctrl+LeftDoubleClick"
    assert bindings._usable("reset", "", "RightDoubleClick") == ""
