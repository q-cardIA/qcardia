"""Hovering a panel gives it the keyboard focus, unless a text field has it. Runs without a display."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QPointF
from PySide6.QtGui import QEnterEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit, QVBoxLayout, QWidget
from qcardia_viewer.view.custom_graphics_view import CustomQGraphicsView
from qcardia_viewer.view.theme import apply_theme


@pytest.fixture
def window():
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    host = QWidget()
    layout = QVBoxLayout(host)
    host.panel = CustomQGraphicsView()
    host.panel.setEnabled(True)
    host.text = QLineEdit()
    layout.addWidget(host.panel)
    layout.addWidget(host.text)
    host.show()
    host.activateWindow()
    assert QTest.qWaitForWindowActive(host)
    return host


# The two tests below need a window the platform can activate. Xvfb runs no window manager,
# and both the offscreen and the xcb plugin abort in Qt rather than fail, so they are left
# out on Linux until the crash is reproduced there. They still run on macOS and Windows.
needs_window_activation = pytest.mark.skipif(
    sys.platform == "linux", reason="window activation aborts on Linux, see the comment above"
)


def _hover(panel):
    point = QPointF(5, 5)
    QApplication.sendEvent(panel, QEnterEvent(point, point, point))


@needs_window_activation
def test_hover_focuses_the_panel(window):
    _hover(window.panel)
    assert window.panel.hasFocus()


@needs_window_activation
def test_hover_keeps_a_text_field_focused(window):
    window.text.setFocus()
    _hover(window.panel)
    assert window.text.hasFocus()


def test_selecting_another_panel_keeps_the_playing_time_axis():
    import numpy as np
    from qcardia_viewer.view.central_display_area_widget import CentralDisplayAreaWidget

    display = CentralDisplayAreaWidget(QWidget())
    display.set_grid_size(1, 2)
    for i, key in enumerate(("CINE_A", "CINE_B")):
        display.register_series(key, np.zeros((4, 1, 8, 8), np.float32), True, (100.0, 200.0))
        display.set_panel_series(i, key)
    display.hold_frame([1], 2)  # panel 1 shows its own frame, with its own time axis
    changed = []
    display.time_axis_changed.connect(lambda *args: changed.append(args))
    display.keep_time_axis = lambda: True  # playing
    display._select_time_axis(1)
    assert changed == []
    display.keep_time_axis = lambda: False
    display._select_time_axis(1)
    assert changed
