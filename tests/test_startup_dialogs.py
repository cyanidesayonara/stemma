"""Startup notices that open a modal box stay shut when no one can answer.

A MainWindow queues its startup notices with ``QTimer.singleShot(0, ...)``.
A window a test leaves behind still fires them in whichever test next runs
an event loop; on a machine with no audio output the "no output devices"
box then blocks or aborts that test (seen in ``test_cli.py``).
"""

import os
from unittest.mock import MagicMock

import pytest

from src.launch_modes import NO_STARTUP_DIALOGS_ENV
from src.ui import main_window


def test_suite_runs_with_startup_dialogs_off():
    assert os.environ.get(NO_STARTUP_DIALOGS_ENV) == "1"


@pytest.fixture
def no_output_devices(monkeypatch):
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setattr(
        main_window, "output_device_indices_with_output", lambda: frozenset(),
    )
    box = MagicMock()
    monkeypatch.setattr(main_window, "QMessageBox", box)
    return box


def test_no_output_warning_is_skipped_when_dialogs_are_off(no_output_devices):
    main_window.MainWindow._maybe_warn_no_audio_output(MagicMock())

    no_output_devices.warning.assert_not_called()


def test_no_output_warning_shows_for_a_user(no_output_devices, monkeypatch):
    monkeypatch.delenv(NO_STARTUP_DIALOGS_ENV, raising=False)

    main_window.MainWindow._maybe_warn_no_audio_output(MagicMock())

    no_output_devices.warning.assert_called_once()


def test_ci_still_skips_the_warning(no_output_devices, monkeypatch):
    monkeypatch.delenv(NO_STARTUP_DIALOGS_ENV, raising=False)
    monkeypatch.setenv("CI", "true")

    main_window.MainWindow._maybe_warn_no_audio_output(MagicMock())

    no_output_devices.warning.assert_not_called()
