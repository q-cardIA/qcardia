"""A window change applies to all series of one sequence. Runs without a display (QT_QPA_PLATFORM=offscreen)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QWidget
from qcardia_viewer.view.central_display_area_widget import CentralDisplayAreaWidget
from qcardia_viewer.view.theme import apply_theme


@pytest.fixture
def display():
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    host = QWidget()
    display = CentralDisplayAreaWidget(host)
    for key in ("CINE_SAX", "CINE_2CH", "LGE_SAX"):
        display.register_series(key, np.zeros((3, 8, 8), np.float32), False, (100.0, 200.0))
    return display


def test_window_applies_to_the_sequence(display):
    display.set_window("CINE_SAX", (120.0, 300.0))
    assert display.window("CINE_2CH") == (120.0, 300.0)
    assert display.window("LGE_SAX") == (100.0, 200.0)


def test_panel_window_stays_own(display):
    display.set_panel_series(0, "CINE_SAX")
    display.set_window("CINE_SAX", (50.0, 80.0), panels=[0])
    assert display.window("CINE_2CH") == (100.0, 200.0)


@pytest.fixture
def own_defaults():
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    display = CentralDisplayAreaWidget(QWidget())
    defaults = {"CINE_SAX": (100.0, 200.0), "CINE_2CH": (110.0, 220.0), "PC_AORTA": (5.0, 50.0), "PC_MPA": (6.0, 60.0)}
    for key, window in defaults.items():
        display.register_series(key, np.zeros((3, 8, 8), np.float32), False, window)
    return display, defaults


def test_flow_vessels_keep_their_own_window(own_defaults):
    display, _ = own_defaults
    display.set_window("PC_AORTA", (7.0, 90.0))
    assert display.window("PC_MPA") == (6.0, 60.0)


def test_reset_all_windows_gives_each_series_its_default(own_defaults):
    display, defaults = own_defaults
    display.set_window("CINE_SAX", (120.0, 300.0))
    display.set_window("PC_AORTA", (7.0, 90.0))
    display.reset_windows()
    for key, window in defaults.items():
        assert display.window(key) == window


def test_double_click_reset_covers_the_sequence(own_defaults):
    display, defaults = own_defaults
    display.set_panel_series(0, "CINE_SAX")
    display.set_window("CINE_SAX", (120.0, 300.0))
    display._on_viewer_action(0, "reset", 0)
    assert display.window("CINE_SAX") == defaults["CINE_SAX"]
    assert display.window("CINE_2CH") == defaults["CINE_2CH"]


def test_link_all_keeps_the_view_of_linked_panels(own_defaults):
    display, _ = own_defaults
    display.set_panel_series(0, "CINE_SAX")
    display.set_panel_series(1, "CINE_2CH")
    display._panel_linked[0], display._panel_linked[1] = True, False
    calls = []
    for i in (0, 1):
        display._panels[i].viewer.set_view = lambda *a, i=i: calls.append(i)
    display.set_all_linked(True)
    assert calls == [1]
