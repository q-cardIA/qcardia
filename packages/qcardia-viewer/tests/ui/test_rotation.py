"""Rotating a panel turns the image about the panel centre and refits it. Runs without a display."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication
from qcardia_viewer.view.custom_graphics_view import CustomQGraphicsView
from qcardia_viewer.view.theme import apply_theme


@pytest.fixture
def panel():
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    panel = CustomQGraphicsView()
    panel.setEnabled(True)
    panel.resize(200, 100)
    panel.show()
    panel.update_slice_view(np.zeros((20, 40), np.uint8))  # a wide image
    app.processEvents()
    return panel


def test_quarter_turn_is_clockwise_and_does_not_zoom(panel):
    scale = panel.transform().m11()
    panel.rotate_by(90)
    turned = panel.transform()
    edge = turned.map(QPointF(1, 0))  # the right edge goes down
    assert (edge.x(), edge.y()) == pytest.approx((0, scale), abs=1e-6)
    assert turned.m12() == pytest.approx(scale)  # the same scale: the corners leave the panel


def test_turning_to_any_angle_keeps_the_scale(panel):
    scale = panel.transform().m11()
    for angle in (30, 45, 100):
        panel.set_rotation(angle)
        assert panel._actual_scale == pytest.approx(scale)


def test_reset_view_removes_the_rotation(panel):
    panel.rotate_by(90)
    panel.reset_view()
    assert panel.transform().m12() == pytest.approx(0)


def test_rotate_drag_turns_freely_and_snaps_with_shift(panel):
    drag = panel._CustomQGraphicsView__rotate_drag
    drag(60, snap=False)  # half a degree per pixel
    assert panel._rotation == pytest.approx(30)
    drag(40, snap=True)  # 20 degrees, snapped to 15
    assert panel._rotation == pytest.approx(15)


def test_default_bindings_do_not_conflict():
    from qcardia_viewer.utils import bindings
    for preset in bindings.PRESETS.values():
        pairs = [(a, b) for a in preset for b in preset if a < b]
        assert not [(a, b) for a, b in pairs if bindings.conflicts(preset[a], preset[b])]


def test_shift_held_before_the_press_still_starts_a_rotate_drag(panel, monkeypatch):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QMouseEvent
    from qcardia_viewer.utils import bindings
    monkeypatch.setitem(bindings._current, "rotate", "R+LeftDrag")
    monkeypatch.setattr(bindings, "held", "R")
    pos = QPointF(50, 50)
    press = QMouseEvent(QEvent.MouseButtonPress, pos, pos, Qt.LeftButton, Qt.LeftButton, Qt.ShiftModifier)
    panel.mousePressEvent(press)
    assert panel._drag == "rotate"


def test_rotating_reports_the_angle(panel):
    seen = []
    panel.rotation_changed.connect(seen.append)
    panel.rotate_by(90)
    panel.reset_view()
    assert seen == [90.0, 0.0]


def test_linked_panels_turn_together_and_an_unlinked_one_stays():
    from qcardia_viewer.view.central_display_area_widget import CentralDisplayAreaWidget
    from PySide6.QtWidgets import QWidget
    QApplication.instance() or QApplication([])
    display = CentralDisplayAreaWidget(QWidget())
    display.set_grid_size(1, 3)
    for i, key in enumerate(("CINE_SAX", "LGE_SAX", "CINE_2CH")):
        display.register_series(key, np.zeros((2, 16, 16), np.float32), False, (100.0, 200.0))
        display.set_panel_series(i, key)
    sax, lge, lax = (display._panels[i].viewer for i in range(3))
    sax.rotate_by(30)
    assert lge._rotation == pytest.approx(30) and lax._rotation == 0  # same plane only
    display._on_viewer_action(1, "link", 0)  # unlink the LGE
    sax.rotate_by(30)
    assert lge._rotation == pytest.approx(30) and sax._rotation == pytest.approx(60)
    display.set_panel_series(2, "LGE_SAX")  # a linked panel dropped into the plane takes its angle
    assert display._panels[2].viewer._rotation == pytest.approx(60)
