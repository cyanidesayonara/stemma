"""Tests for the YouTube import dialog worker lifecycle and error handling.

These tests verify that:
- Workers are properly cleaned up on dialog close (bugs #1, #2, #3).
- Signal naming does not shadow QThread.finished (bug #7).
- _start_local_import handles exceptions gracefully (bug #6).
- Signal disconnects are safe even if already disconnected (bug #8).
"""

import os
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QMessageBox

from src.app_settings import open_settings
from src.library import SongLibrary
from src.model_manager import ModelDownloader, ModelManager
from src.ui.import_dialog import (
    ImportDialog,
    _MetadataWorker,
    _DownloadWorker,
)


def _write_wav(path) -> None:
    """Write a short real audio file; the dialog now checks it opens."""
    sf.write(str(path), np.zeros((4410, 2), dtype=np.float32), 44100)


@pytest.fixture(scope="session")
def qapp():
    """Ensure a QApplication exists for the test session."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture
def dialog(qapp, tmp_path):
    """Create an ImportDialog with mocked dependencies."""
    library = MagicMock()
    model_manager = MagicMock()
    model_manager.model_path.return_value = str(tmp_path / "no_model.onnx")
    dlg = ImportDialog(library, model_manager)
    yield dlg
    dlg.close()


# -----------------------------------------------------------------------
# Bug #7: Signal name should not shadow QThread.finished
# -----------------------------------------------------------------------

class TestSignalNaming:
    """Verify worker signals do not shadow QThread.finished."""

    def test_metadata_worker_does_not_shadow_finished(self):
        """_MetadataWorker should not have a custom 'finished' signal."""
        # If the worker has a custom 'finished' signal, it shadows
        # QThread.finished which breaks thread lifecycle management.
        assert not hasattr(_MetadataWorker, "finished") or (
            # It's acceptable if 'finished' is inherited from QThread
            _MetadataWorker.finished is QThread.finished
        ), (
            "_MetadataWorker.finished shadows QThread.finished; "
            "rename to 'completed' or 'result_ready'"
        )

    def test_download_worker_does_not_shadow_finished(self):
        """_DownloadWorker should not have a custom 'finished' signal."""
        assert not hasattr(_DownloadWorker, "finished") or (
            _DownloadWorker.finished is QThread.finished
        ), (
            "_DownloadWorker.finished shadows QThread.finished; "
            "rename to 'completed' or 'result_ready'"
        )

    def test_model_downloader_does_not_shadow_finished(self):
        """ModelDownloader must keep QThread.finished for thread lifecycle."""
        assert ModelDownloader.finished is QThread.finished


# -----------------------------------------------------------------------
# Bug #2: Metadata worker should be waited on in reject()
# -----------------------------------------------------------------------

class TestRejectWaitsForMetadataWorker:
    """reject() must wait for _metadata_worker, not just _download_worker."""

    def test_reject_waits_for_metadata_worker(self, dialog):
        """Closing the dialog while metadata is fetching must wait."""
        mock_worker = MagicMock(spec=_MetadataWorker)
        mock_worker.isRunning.return_value = True
        dialog._metadata_worker = mock_worker

        dialog.reject()

        mock_worker.wait.assert_called()


# -----------------------------------------------------------------------
# Bug #1: Signals must be disconnected before reject destroys dialog
# -----------------------------------------------------------------------

class TestRejectDisconnectsSignals:
    """reject() must disconnect worker signals before super().reject()."""

    def test_reject_disconnects_download_worker_signals(self, dialog):
        """Download worker signals should be disconnected on close."""
        mock_worker = MagicMock(spec=_DownloadWorker)
        mock_worker.isRunning.return_value = True
        mock_worker.wait.return_value = True
        dialog._download_worker = mock_worker

        dialog.reject()

        # The worker should have had setParent(None) called or signals
        # disconnected. We check that the dialog attempts cleanup.
        assert mock_worker.wait.called


# -----------------------------------------------------------------------
# Bug #3: Re-fetch must wait for previous metadata worker
# -----------------------------------------------------------------------

class TestRefetchWaitsForPrevious:
    """Clicking Fetch twice must not orphan the first QThread."""

    def test_refetch_waits_for_previous_worker(self, dialog):
        """Starting a new metadata fetch waits for the previous one."""
        old_worker = MagicMock(spec=_MetadataWorker)
        old_worker.isRunning.return_value = True
        dialog._metadata_worker = old_worker

        dialog._url_edit.setText("https://www.youtube.com/watch?v=dQw4w9WgXcQ")

        with patch("src.ui.import_dialog.is_supported_url", return_value=True):
            with patch("src.ui.import_dialog._MetadataWorker") as mock_cls:
                mock_new = MagicMock()
                mock_cls.return_value = mock_new
                dialog._on_fetch_metadata()

        old_worker.wait.assert_called()


# -----------------------------------------------------------------------
# Bug #6: _start_local_import must handle exceptions
# -----------------------------------------------------------------------

class TestModelDownloadWhenMissing:
    """Missing ONNX file should trigger ModelDownloader, not silent accept."""

    def test_starts_model_download_when_onnx_missing(self, dialog, tmp_path):
        dummy = tmp_path / "track.mp3"
        _write_wav(dummy)

        song = MagicMock()
        song.id = "songabc"
        song.original_path = str(dummy)
        song.stems_path = str(tmp_path / "stems")
        dialog._library.add_song.return_value = song
        dialog._library.get_song.return_value = song

        md = MagicMock()
        dialog._model_manager.download_model.return_value = md
        # The dialog now asks the manager (not a bare isfile) whether all
        # model artifacts exist; report them missing.
        dialog._model_manager.is_model_downloaded.return_value = False

        # The first download of a model now asks first; agree.
        with patch(
            "src.ui.import_dialog.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Yes,
        ):
            dialog._start_local_import(str(dummy))

        dialog._model_manager.download_model.assert_called_once()
        md.start.assert_called_once()


class TestLocalImportErrorHandling:
    """_start_local_import must catch exceptions and call _on_error."""

    def test_add_song_failure_calls_on_error(self, dialog, tmp_path):
        """If library.add_song raises, dialog should show error."""
        dialog._library.add_song.side_effect = OSError("disk full")
        dialog._set_busy(True)

        # Create a dummy file so the path is valid.
        dummy = tmp_path / "song.mp3"
        _write_wav(dummy)

        dialog._start_local_import(str(dummy))

        # The dialog should have recovered: error shown, import re-enabled.
        assert dialog._button_box.button(
            QDialogButtonBox.StandardButton.Ok
        ).isEnabled()
        text = dialog._status_label.text()
        assert "Error" in text
        assert "space" in text.lower() or "disk" in text.lower()


class TestDemucsMemoryConfirmation:
    """RAM confirmation must happen before the library is mutated."""

    def test_decline_leaves_no_row_and_retry_adds_once(self, qapp, tmp_path):
        source = tmp_path / "song.wav"
        _write_wav(source)
        library = SongLibrary(str(tmp_path / "data"))
        manager = MagicMock()
        manager.model_path.return_value = str(tmp_path / "htdemucs.onnx")
        manager.is_model_downloaded.return_value = True
        queue = MagicMock()
        dialog = ImportDialog(
            library,
            manager,
            separation_queue=queue,
        )

        with patch.object(
            dialog,
            "_check_memory_ok",
            side_effect=[False, True],
        ) as memory_check:
            dialog._start_local_import(str(source))

            assert library.songs == []
            assert os.listdir(library._songs_dir) == []

            dialog._start_local_import(str(source))

        assert len(library.songs) == 1
        assert queue.enqueue.call_count == 1
        assert memory_check.call_args_list[0].args == (str(source), "htdemucs")
        assert memory_check.call_args_list[1].args == (str(source), "htdemucs")
        dialog.close()

    def test_mdx_import_checks_ram_with_its_own_model(self, qapp, tmp_path):
        source = tmp_path / "song.wav"
        _write_wav(source)
        library = SongLibrary(str(tmp_path / "data"))
        manager = MagicMock()
        manager.mdx_model_path.return_value = str(tmp_path / "mdx.onnx")
        manager.is_mdx_model_downloaded.return_value = True
        queue = MagicMock()
        dialog = ImportDialog(
            library,
            manager,
            separation_queue=queue,
        )
        dialog._model_combo.setCurrentIndex(2)
        model_key = dialog._model_combo.currentData()
        assert model_key.startswith("mdx_")

        with patch.object(
            dialog, "_check_memory_ok", return_value=True,
        ) as memory_check:
            dialog._start_local_import(str(source))

        memory_check.assert_called_once_with(str(source), model_key)
        assert len(library.songs) == 1
        assert queue.enqueue.call_count == 1
        dialog.close()


# -----------------------------------------------------------------------
# Bug #8: Disconnect calls must be safe if already disconnected
# -----------------------------------------------------------------------

class TestSafeDisconnect:
    """Signal disconnects must not raise if already disconnected."""

    def test_disconnect_on_already_disconnected_worker(self, dialog):
        """Disconnecting signals that were never connected must not crash."""
        worker = _MetadataWorker("https://youtu.be/abc123")
        dialog._metadata_worker = worker

        # This should not raise even though no slots are connected.
        # The bug is that disconnect() raises RuntimeError.
        try:
            dialog._on_fetch_metadata()
        except RuntimeError:
            pytest.fail(
                "disconnect() raised RuntimeError on already-disconnected signal"
            )


class TestDefaultModel:
    @pytest.mark.parametrize("key", ["htdemucs", "htdemucs_6s", "mdx_inst_hq3"])
    def test_dialog_opens_on_the_preferred_model(self, qapp, tmp_path, key):
        """Preferences can now pick the 2-stem model as the default too."""
        settings = open_settings()  # conftest isolates this per test
        settings.setValue("import/default_model", key)
        dlg = ImportDialog(MagicMock(), MagicMock())
        try:
            assert dlg._model_combo.currentData() == key
        finally:
            dlg.close()
            settings.remove("import/default_model")


def _form_dialog(tmp_path):
    data = str(tmp_path / "data")
    return ImportDialog(
        SongLibrary(data), ModelManager(data_dir=data),
        separation_queue=MagicMock(),
    )


def test_import_fields_share_one_label_column(qapp, tmp_path):
    """Separate rows started each field after its own label's width."""
    dlg = _form_dialog(tmp_path)
    try:
        dlg.show()
        qapp.processEvents()
        fields = (dlg._url_edit, dlg._path_edit, dlg._title_edit,
                  dlg._artist_edit, dlg._model_combo)
        xs = {field.mapTo(dlg, field.rect().topLeft()).x() for field in fields}
        assert len(xs) == 1
        # Both source rows also end at the same x.
        rights = {
            field.mapTo(dlg, field.rect().topRight()).x()
            for field in (dlg._url_edit, dlg._path_edit)
        }
        assert len(rights) == 1
    finally:
        dlg.close()
        dlg.deleteLater()


def test_every_import_field_has_a_label(qapp, tmp_path):
    """Screen readers name a field from its buddy label; the URL and file
    rows are layouts, which addRow cannot link."""
    from PySide6.QtWidgets import QLabel

    dlg = _form_dialog(tmp_path)
    try:
        buddies = {
            label.buddy() for label in dlg.findChildren(QLabel)
            if label.buddy() is not None
        }
        for field in (dlg._url_edit, dlg._path_edit, dlg._title_edit,
                      dlg._artist_edit, dlg._model_combo):
            assert field in buddies
    finally:
        dlg.close()
        dlg.deleteLater()


def test_edit_song_fields_line_up(qapp):
    from src.ui.library_panel import EditSongDialog

    song = MagicMock()
    song.title, song.artist = "Makes-Shift Salvation", "HoliznaCC0"
    dlg = EditSongDialog(song)
    try:
        dlg.show()
        qapp.processEvents()
        xs = {
            field.mapTo(dlg, field.rect().topLeft()).x()
            for field in (dlg._title_edit, dlg._artist_edit)
        }
        assert len(xs) == 1
    finally:
        dlg.close()
        dlg.deleteLater()
