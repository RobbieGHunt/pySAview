import json
from PyQt6.QtCore import QSettings
from pySAview.ui.main_window import MainWindow, QFileDialog
from pySAview.ui.preferences import save_preferences


def test_preferences_roundtrip_empty_workspace(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat)
    first = MainWindow(settings=settings)
    qtbot.addWidget(first)
    first.last_load_directory = str(tmp_path)
    first.act_dark_mode.setChecked(True)
    chart = first.view_charts
    chart.combo_up_colormap.setCurrentText("viridis")
    chart.combo_sigma.setCurrentIndex(chart.combo_sigma.findData(3))
    chart.chk_show_legend.setChecked(False)
    chart.chk_show_data_panel.setChecked(False)
    chart.spin_axis_font_size.setValue(17)
    chart.spin_style_controls["d"]["marker_size"].setValue(9)
    chart.spin_style_controls["u"]["symbol"].setCurrentIndex(chart.spin_style_controls["u"]["symbol"].findData("star"))
    chart.combo_symbol_mode.setCurrentIndex(chart.combo_symbol_mode.findData("scan"))
    chart._on_shade_range_changed(.2, .8)
    chart.combo_norm.setCurrentIndex(chart.combo_norm.findData("monitor"))
    chart.chk_waterfall.setChecked(True)
    chart.spin_waterfall_spacing.setValue(.5)
    chart.chk_log_y.setChecked(False)
    save_preferences(first)
    second = MainWindow(settings=settings)
    qtbot.addWidget(second)
    restored = second.view_charts
    assert not second.loaded_scans
    assert second.last_load_directory == str(tmp_path)
    assert second.is_dark_mode
    assert restored.combo_up_colormap.currentText() == "viridis"
    assert restored.combo_sigma.currentData() == 3
    assert not restored.chk_show_legend.isChecked()
    assert not restored.legend.isVisible()
    assert restored.bottom_tabs.isHidden()
    assert restored.spin_axis_font_size.value() == 17
    assert restored.spin_style_controls["d"]["marker_size"].value() == 9
    assert restored.spin_style_controls["u"]["symbol"].currentData() == "star"
    assert restored.combo_symbol_mode.currentData() == "scan"
    assert restored.shade_range == (.2, .8)
    assert restored.combo_norm.currentData() == "monitor"
    assert restored.chk_waterfall.isChecked()
    assert restored.combo_waterfall_mode.isEnabled()
    assert restored.spin_waterfall_spacing.value() == .5
    assert not restored.chk_log_y.isChecked()


def test_open_dialog_remembers_directory(qtbot, tmp_path, monkeypatch):
    window = MainWindow()
    qtbot.addWidget(window)
    window.last_load_directory = str(tmp_path)
    captured = []
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a: (captured.append(a[2]) or [], ""))
    window._on_action_open()
    window._on_action_add()
    assert captured == [str(tmp_path)] * 2


def test_invalid_preferences_use_defaults(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat)
    settings.setValue("preferences", json.dumps(dict(version=1, controls={"spin_wavelength": -9, "combo_norm": "missing"}, shades=[-1, 5])))
    window = MainWindow(settings=settings)
    qtbot.addWidget(window)
    assert window.view_charts.spin_wavelength.value() == 5.21
    assert window.view_charts.combo_norm.currentData() == "raw"
    assert window.view_charts.combo_up_colormap.currentText() == "Reds"
    assert window.view_charts.shade_range == (0.35, 0.90)


def test_startup_only_opens_explicit_file(monkeypatch):
    from pySAview import app
    opened = []
    class Window:
        def load_file(self, p): opened.append(p)
        def show(self): pass
    class Application:
        def exec(self): return 0
    monkeypatch.setattr(app, "MainWindow", Window)
    monkeypatch.setattr(app, "create_app", Application)
    monkeypatch.setattr("sys.argv", ["pySAview"])
    assert app.main() == 0
    assert opened == []


def test_preferences_dialog_roundtrip_all_new_settings(qtbot, qapp, tmp_path, monkeypatch):
    from pathlib import Path
    from pySAview.ui.preferences import apply_saved_scale_factor_env, read_saved_scale_factor
    from pySAview.ui.preferences_dialog import PreferencesDialog

    settings = QSettings(str(tmp_path / "prefs_full.ini"), QSettings.Format.IniFormat)
    export_dir = tmp_path / "exports"
    export_dir.mkdir()

    first = MainWindow(settings=settings)
    qtbot.addWidget(first)
    try:
        assert first.act_preferences.shortcut().toString() == "Ctrl+,"
        dlg = PreferencesDialog(first)
        qtbot.addWidget(dlg)

        dlg.combo_theme.setCurrentIndex(dlg.combo_theme.findData(True))
        dlg.spin_ui_font.setValue(16)
        dlg.combo_ui_scale.setCurrentIndex(dlg.combo_ui_scale.findData("1.25"))
        assert not dlg.lbl_restart_hint.isHidden()
        dlg.spin_plot_font.setValue(15)
        dlg.chk_remember_window.setChecked(True)
        dlg.chk_auto_refresh.setChecked(True)
        dlg.combo_refresh_interval.setCurrentIndex(dlg.combo_refresh_interval.findData(15))
        dlg.chk_export_light_bg.setChecked(True)
        dlg.combo_png_scale.setCurrentIndex(dlg.combo_png_scale.findData(2))
        dlg.combo_dat_angle.setCurrentIndex(dlg.combo_dat_angle.findData("Degrees"))
        dlg.chk_include_resolution.setChecked(False)
        dlg.edit_export_dir.setText(str(export_dir))

        first.resize(760, 560)
        dlg.apply_to_window()

        # Live UI font size & plot font size across all plot tabs
        assert "font-size: 16px;" in qapp.styleSheet()
        assert first.view_charts.spin_axis_font_size.value() == 15
        assert first.view_detector.plot_2d.getAxis("left").style["tickFont"].pointSizeF() == 15.0
        assert first.view_offspec.plot.getAxis("left").style["tickFont"].pointSizeF() == 15.0
        assert first.view_hierarchy.plot_widget.getAxis("left").style["tickFont"].pointSizeF() == 15.0

        # Scale factor startup helper reads persisted scale into QT_SCALE_FACTOR
        assert read_saved_scale_factor(settings) == "1.25"
        monkeypatch.delenv("QT_SCALE_FACTOR", raising=False)
        assert apply_saved_scale_factor_env(settings) == "1.25"
        assert "1.25" == __import__("os").environ.get("QT_SCALE_FACTOR")
        monkeypatch.delenv("QT_SCALE_FACTOR", raising=False)

        # Second window restores every preference including window size
        second = MainWindow(settings=settings)
        qtbot.addWidget(second)
        try:
            assert second.is_dark_mode is True
            assert second.ui_font_size == 16
            assert second.ui_scale_factor == "1.25"
            assert second.plot_font_size == 15
            assert second.remember_window_size is True
            assert second.width() == 760
            assert second.height() == 560
            assert second.auto_refresh_enabled is True
            assert second.auto_refresh_interval_s == 15
            assert second.export_prefs.light_background is True
            assert second.export_prefs.png_scale == 2
            assert second.export_prefs.dat_angle_unit == "Degrees"
            assert second.export_prefs.include_resolution is False
            assert second.export_prefs.export_directory == str(export_dir)
            assert second.view_charts.combo_dat_angle.currentData() == "Degrees"

            # Newly loaded scan picks up default include_resolution=False from preferences
            example = Path(__file__).resolve().parent.parent / "example_data" / "005572.nxs"
            assert second.load_file(example)
            assert second.loaded_scans[str(example.resolve())].reduction_params.include_resolution is False
        finally:
            second.close()
    finally:
        first.close()


def test_export_preferences_light_bg_png_scale_and_directory(qtbot, tmp_path, monkeypatch):
    from PyQt6.QtGui import QImage
    from pySAview.tests.test_processing_ui import scan
    from pySAview.ui.plot_tools import ExportPreferences, ask_output_path, save_plot_image, set_export_preferences

    settings = QSettings(str(tmp_path / "prefs_export.ini"), QSettings.Format.IniFormat)
    export_dir = tmp_path / "my_exports"
    export_dir.mkdir()

    win = MainWindow(settings=settings)
    qtbot.addWidget(win)
    try:
        win.act_dark_mode.setChecked(True)
        win.view_charts.add_scan(scan())
        win.resize(960, 680)
        win.show()
        qtbot.wait(30)

        # Default export directory is suggested by ask_output_path
        win.export_prefs = ExportPreferences(
            light_background=True,
            png_scale=2,
            dat_angle_unit="Qz",
            include_resolution=True,
            export_directory=str(export_dir),
        )
        set_export_preferences(win.export_prefs)

        seen_suggested = []
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            lambda _p, _t, suggested, _f: (seen_suggested.append(suggested) or "", ""),
        )
        ask_output_path(win, "Save", "sample_refl.png", "PNG (*.png)", ())
        assert seen_suggested == [str(export_dir / "sample_refl.png")]

        # 1x vs 2x PNG export + white background while live plot stays Dark Mode
        out_1x = tmp_path / "fig_1x.png"
        out_2x = tmp_path / "fig_2x.png"
        save_plot_image(win.view_charts.plot_widget.plotItem, out_1x, light_background=True, png_scale=1)
        save_plot_image(win.view_charts.plot_widget.plotItem, out_2x, light_background=True, png_scale=2)

        img_1x = QImage(str(out_1x))
        img_2x = QImage(str(out_2x))
        assert not img_1x.isNull() and not img_2x.isNull()
        assert img_2x.width() >= int(img_1x.width() * 1.8)
        # Exported image background is white (light mode)
        corner = img_2x.pixelColor(2, 2)
        assert corner.red() > 240 and corner.green() > 240 and corner.blue() > 240
        # Live plot remains Dark Mode
        assert win.view_charts.plot_widget.backgroundBrush().color().lightness() < 64
    finally:
        set_export_preferences(ExportPreferences())
        win.close()


def test_auto_refresh_timer_lifecycle_and_quiet_tick(qtbot, tmp_path):
    from pySAview.tests.test_import_folder import _write_synthetic_nxs

    settings = QSettings(str(tmp_path / "prefs_auto.ini"), QSettings.Format.IniFormat)
    folder = tmp_path / "watched"
    folder.mkdir()
    _write_synthetic_nxs(folder / "000100.nxs", run_number=100, n_frames=5)

    win = MainWindow(settings=settings)
    qtbot.addWidget(win)
    try:
        win.auto_refresh_enabled = True
        win.auto_refresh_interval_s = 10
        win._apply_user_preferences(save=True)
        # No import folder yet -> timer stays inactive
        assert not win._auto_refresh_timer.isActive()

        # Setting import folder activates timer and shows subtle Auto label
        assert win.set_import_directory(folder, sync=True)
        assert win._auto_refresh_timer.isActive()
        assert win._auto_refresh_timer.interval() == 10_000
        assert "Auto 10s" in win.session_files_view.lbl_import_folder_title.text()

        # Unchanged auto-refresh tick stays quiet (does not clobber status bar)
        win.status_bar.showMessage("Keep this message")
        win._on_auto_refresh_tick()
        assert win.status_bar.currentMessage() == "Keep this message"

        # New file arrives -> auto-refresh tick imports it automatically
        p2 = _write_synthetic_nxs(folder / "000101.nxs", run_number=101, n_frames=6)
        win._on_auto_refresh_tick()
        qtbot.waitUntil(lambda: not win._load_jobs, timeout=30000)
        assert str(p2.resolve()) in win.loaded_scans

        # Clearing import folder stops the timer
        win.clear_import_directory()
        assert not win._auto_refresh_timer.isActive()
        assert win.session_files_view.lbl_import_folder_title.text() == "Import Folder:"
    finally:
        win.close()


def test_reset_preferences_restores_defaults_without_losing_scans_or_rois(qtbot, tmp_path, monkeypatch):
    from pathlib import Path
    from PyQt6.QtWidgets import QMessageBox
    from pySAview.ui.plot_tools import ExportPreferences
    from pySAview.ui.preferences import reset_preferences
    from pySAview.ui.preferences_dialog import PreferencesDialog

    settings = QSettings(str(tmp_path / "prefs_reset.ini"), QSettings.Format.IniFormat)
    example = Path(__file__).resolve().parent.parent / "example_data" / "005572.nxs"

    win = MainWindow(settings=settings)
    qtbot.addWidget(win)
    try:
        assert win.load_file(example)
        key = str(example.resolve())
        custom_roi = (350.0, 385.0, 290.0, 740.0)
        win.loaded_scans[key].working_detector_roi = custom_roi

        win.act_dark_mode.setChecked(True)
        win.ui_font_size = 18
        win.ui_scale_factor = "1.5"
        win.plot_font_size = 17
        win.remember_window_size = False
        win.auto_refresh_enabled = True
        win.auto_refresh_interval_s = 60
        win.export_prefs = ExportPreferences(
            light_background=True, png_scale=3, dat_angle_unit="Radians", include_resolution=False, export_directory=str(tmp_path)
        )
        win._apply_user_preferences(save=True)

        dlg = PreferencesDialog(win)
        qtbot.addWidget(dlg)
        monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_kw: QMessageBox.StandardButton.Yes)
        dlg.btn_reset.click()

        assert win.is_dark_mode is False
        assert win.ui_font_size == 13
        assert win.ui_scale_factor == "auto"
        assert win.plot_font_size == 11
        assert win.remember_window_size is True
        assert win.auto_refresh_enabled is False
        assert win.auto_refresh_interval_s == 30
        assert win.export_prefs == ExportPreferences()
        assert win.view_charts.shade_range == (0.35, 0.90)
        assert win.view_charts.combo_symbol_mode.currentData() == "spin"
        assert win.view_charts.spin_style_controls["u"]["symbol"].currentData() == "o"
        assert win.view_charts.spin_style_controls["d"]["symbol"].currentData() == "s"
        # Loaded scan and its working ROI are completely preserved
        assert key in win.loaded_scans
        assert win.loaded_scans[key].working_detector_roi == custom_roi
    finally:
        win.close()


def test_legacy_preference_keys_values_and_unload_aliases(qtbot, tmp_path):
    """Legacy QSettings keys/values migrate cleanly and unload/close aliases stay wired."""
    settings = QSettings(str(tmp_path / "legacy_prefs.ini"), QSettings.Format.IniFormat)
    settings.setValue(
        "preferences",
        json.dumps(
            dict(
                version=1,
                controls={
                    "combo_norm": "monitor_time",
                    "offspec/combo_y_axis": "q",
                },
            )
        ),
    )
    window = MainWindow(settings=settings)
    qtbot.addWidget(window)
    try:
        assert window.view_charts.combo_norm.currentData() == "monitor_cps"
        assert window.view_offspec.combo_axes.currentData() == "q"

        # Unload / Close backward-compatible aliases stay synchronized
        assert window.act_unload_file is window.act_close_file
        assert window.unload_active_file == window.close_active_file
        assert window.session_files_view.btn_unload is window.session_files_view.btn_close
        fired = []
        window.session_files_view.close_requested.connect(lambda: fired.append("close"))
        window.session_files_view.unload_requested.connect(lambda: fired.append("unload"))
        window.session_files_view.btn_unload.click()
        assert len(fired) == 2 and set(fired) == {"unload", "close"}
    finally:
        window.close()


def test_spin_filter_not_sticky_across_launches_in_global_preferences(qtbot, tmp_path):
    """Global QSettings must never persist a restrictive spin filter (e.g. 'nsf') that hides 4-ch ud/du on fresh launch."""
    settings = QSettings(str(tmp_path / "stale_spin_prefs.ini"), QSettings.Format.IniFormat)
    settings.setValue(
        "preferences",
        json.dumps(
            dict(
                version=1,
                controls={
                    "combo_spin": "nsf",
                    "combo_norm": "monitor",
                },
            )
        ),
    )
    first = MainWindow(settings=settings)
    qtbot.addWidget(first)
    try:
        # Stale combo_spin="nsf" in QSettings is ignored; Scan Charts starts on "split"
        assert first.view_charts.combo_spin.currentData() == "split"
        assert first.view_charts.combo_norm.currentData() == "monitor"

        # Changing combo_spin to "nsf" and saving global preferences must not persist combo_spin
        first.view_charts.combo_spin.setCurrentIndex(first.view_charts.combo_spin.findData("nsf"))
        save_preferences(first)
    finally:
        first.close()

    second = MainWindow(settings=settings)
    qtbot.addWidget(second)
    try:
        assert second.view_charts.combo_spin.currentData() == "split"
    finally:
        second.close()
