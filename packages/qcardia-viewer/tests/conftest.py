"""Destroy the widgets of a test module before the next one starts.

Every ui test module makes its own top-level widgets and shows them, and none of them
takes the widgets down again. They therefore pile up under the one QApplication that the
modules share, and Python frees them at a garbage collection of its own choosing. On
Linux that order makes Qt abort the process, with no Python traceback, as soon as a later
module adds more widgets. macOS survives the same suite, which is why this only shows in
CI. Module scope, so that a module's own fixtures, function and module scoped alike, keep
their widgets for as long as the module runs.
"""

import pytest
from PySide6.QtWidgets import QApplication


@pytest.fixture(autouse=True, scope="module")
def _destroy_widgets_after_each_module():
    yield
    app = QApplication.instance()
    if app is None:
        return
    for widget in app.topLevelWidgets():
        widget.close()
        widget.deleteLater()
    app.processEvents()
