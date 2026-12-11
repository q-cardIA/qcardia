"""The clock toggle of a panel. Runs without a display (QT_QPA_PLATFORM=offscreen)."""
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
    display = CentralDisplayAreaWidget(QWidget())
    display.register_series("CINE_SAX", np.zeros((3, 4, 8, 8), np.float32), True, (100.0, 200.0))
    display.set_panel_series(0, "CINE_SAX")
    return display


def test_clock_is_lit_while_synced_and_crossed_when_not(display):
    button = display._panels[0].viewer._time_button
    assert button.isChecked()  # synced with the others by default
    display._on_viewer_action(0, "own_frame", 0)
    assert not button.isChecked() and not button.isHidden()  # crossed out, faded, still shown without hover
    display._on_viewer_action(0, "own_frame", 0)
    assert button.isChecked()


def test_contour_button_only_for_segmentable_series(display):
    display.register_series("LGE_SAX", np.zeros((3, 8, 8), np.float32), False, (100.0, 200.0))
    display.segmentable_series = ("CINE_SAX",)
    display.set_panel_series(0, "CINE_SAX")
    display.set_panel_series(1, "LGE_SAX")
    for i, shown in ((0, True), (1, False)):
        viewer = display._panels[i].viewer
        viewer.enterEvent(None)  # hover
        assert (not viewer._contour_button.isHidden()) is shown


def test_unlink_and_unsync_all_panels(display):
    display.register_series("CINE_2CH", np.zeros((3, 4, 8, 8), np.float32), True, (100.0, 200.0))
    display.set_panel_series(1, "CINE_2CH")
    display.set_all_linked(False)
    assert not any(display._panel_linked[i] for i in (0, 1))
    assert not display._panels[0].viewer._link_button.isChecked()
    display.set_all_time_synced(False)
    assert display._panel_time[0] and display._panel_time[1] and display._panel_time[0] != display._panel_time[1]
    assert not display._panels[1].viewer._time_button.isChecked()
    display.set_all_time_synced(True)
    display.set_all_linked(True)
    assert not display._panel_time[0] and not display._panel_time[1]
    assert display._panel_linked[0] and display._panel_linked[1]
