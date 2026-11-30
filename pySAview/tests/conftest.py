import pytest
from PyQt6.QtCore import QEvent, QSettings
from PyQt6.QtWidgets import QApplication


@pytest.fixture(autouse=True)
def isolate_preferences(tmp_path, monkeypatch):
    def _isolated_settings(*_a, **_kw):
        return QSettings(str(tmp_path / "preferences.ini"), QSettings.Format.IniFormat)

    monkeypatch.setattr("pySAview.ui.main_window.QSettings", _isolated_settings)
    monkeypatch.setattr("pySAview.ui.preferences.QSettings", _isolated_settings)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item):
    result = yield
    app = QApplication.instance()
    if app is not None:
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
    return result
