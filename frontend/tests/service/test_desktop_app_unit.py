from unittest.mock import MagicMock, patch

import pytest

from izvoria_desktop.service import desktop_app


@pytest.fixture
def wiring():
    bridge = MagicMock()
    app = MagicMock()
    app.exec.return_value = 0
    with patch("PySide6.QtWidgets.QApplication", return_value=app), \
            patch("izvoria_desktop.service.engine_bridge.EngineBridge", return_value=bridge), \
            patch("izvoria_desktop.ui.main_window.MainWindow") as window_cls, \
            patch("izvoria_desktop.service.log_relay.LogRelay"), \
            patch("izvoria_desktop.ui.icons.app_icon"), \
            patch.object(desktop_app, "build_gateway"), \
            patch.object(desktop_app, "configure_logging"), \
            patch.object(desktop_app, "_assert_single_qt"):
        yield bridge, window_cls.return_value


class TestRun:
    def test_the_window_icon_is_the_app_mark(self, wiring):
        app = MagicMock()
        app.exec.return_value = 0
        with patch("PySide6.QtWidgets.QApplication", return_value=app), \
                patch("izvoria_desktop.ui.icons.app_icon") as app_icon:
            desktop_app.run(["onyx"])

        app.setWindowIcon.assert_called_once_with(app_icon.return_value)

    def test_autostart_boots_once_after_the_window_is_shown(self, wiring):
        bridge, window = wiring
        order = []
        window.show.side_effect = lambda: order.append("show")
        bridge.boot.side_effect = lambda: order.append("boot")

        assert desktop_app.run(["onyx"], autostart=True) == 0

        bridge.boot.assert_called_once_with()
        assert order == ["show", "boot"]

    def test_without_autostart_waits_for_the_start_button(self, wiring):
        bridge, _window = wiring

        desktop_app.run(["onyx"])

        bridge.boot.assert_not_called()

    def test_the_flag_picks_the_mode(self, wiring):
        with patch("izvoria_desktop.ui.theme.use") as use:
            desktop_app.run(["onyx"], mode="light")
        use.assert_called_once_with("light")

    def test_the_environment_picks_it_when_nothing_else_does(self, wiring, monkeypatch):
        monkeypatch.setenv("ONYX_MODE", "light")
        with patch("izvoria_desktop.ui.theme.use") as use:
            desktop_app.run(["onyx"])
        use.assert_called_once_with("light")

    def test_the_default_is_dark(self, wiring, monkeypatch):
        monkeypatch.delenv("ONYX_MODE", raising=False)
        with patch("izvoria_desktop.ui.theme.use") as use:
            desktop_app.run(["onyx"])
        use.assert_called_once_with("dark")

    def test_the_mode_picked_in_the_app_beats_the_environment(self, wiring, monkeypatch):
        from izvoria_desktop.ui import appearance

        monkeypatch.setenv("ONYX_MODE", "dark")
        appearance.save_mode("light")
        with patch("izvoria_desktop.ui.theme.use") as use:
            desktop_app.run(["onyx"])
        use.assert_called_once_with("light")

    def test_an_explicit_flag_beats_the_mode_picked_in_the_app(self, wiring):
        from izvoria_desktop.ui import appearance

        appearance.save_mode("light")
        with patch("izvoria_desktop.ui.theme.use") as use:
            desktop_app.run(["onyx"], mode="dark")
        use.assert_called_once_with("dark")


class TestEnqueueArgument:
    def test_kind_language_and_a_path_with_spaces_and_colons(self):
        from izvoria_desktop.domain.enums import IngestMode
        from izvoria_desktop.service.desktop_app import parse_enqueue
        spec = parse_enqueue("video:en:/data/Axia Futures - Trading Decoded (1-week)/")
        assert (spec.mode, spec.language, spec.targets) == (
            IngestMode.VIDEO, "en", ("/data/Axia Futures - Trading Decoded (1-week)/",))

    def test_the_language_defaults_to_english(self):
        from izvoria_desktop.service.desktop_app import parse_enqueue
        spec = parse_enqueue("document:/data/a:b")
        assert (spec.language, spec.targets) == ("en", ("/data/a:b",))

    def test_an_unknown_kind_is_refused(self):
        import pytest
        from izvoria_desktop.service.desktop_app import parse_enqueue
        with pytest.raises(ValueError):
            parse_enqueue("movie:/data")
