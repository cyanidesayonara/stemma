"""Tests for the MultiTrackPlayer."""

import logging
import os
from unittest.mock import PropertyMock, patch

import numpy as np
import pytest
import sounddevice as sd
import soundfile as sf
from PySide6.QtWidgets import QApplication

from src.player import MultiTrackPlayer, _SourceReader, next_take_number
from src.stem_tone import StemEq
from tests.click_metric import click_db
from tests.test_stem_tone import CLICK_LIMIT_DB


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def mock_stems(tmp_path):
    """Create fake stereo WAV stems for testing."""
    stems_dir = tmp_path / "stems"
    stems_dir.mkdir()
    paths = {}
    
    # 1 second of audio at 44.1kHz
    sr = 44100
    frames = sr * 1
    
    # Create distinguishable dummy audio for each stem
    signals = {
        "vocals": np.ones((frames, 2), dtype=np.float32) * 0.1,
        "drums": np.ones((frames, 2), dtype=np.float32) * 0.2,
        "bass": np.ones((frames, 2), dtype=np.float32) * 0.3,
    }
    
    for name, data in signals.items():
        path = stems_dir / f"{name}.wav"
        sf.write(str(path), data, sr)
        paths[name] = str(path)
        
    return paths


class TestMultiTrackPlayerLoad:
    
    def test_load_stems_sets_properties(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        
        assert player._sample_rate == 44100
        assert player.total_seconds == 1.0
        assert player._total_frames == 44100
        assert len(player._stems) == 3
        # Ensure it loaded as stereo
        assert player._stems["vocals"].shape == (44100, 2)

    def test_load_mono_to_stereo(self, tmp_path):
        mono_path = tmp_path / "mono.wav"
        # 1 sec mono
        sf.write(str(mono_path), np.ones((44100,), dtype=np.float32), 44100)
        
        player = MultiTrackPlayer()
        player.load_stems({"mono_stem": str(mono_path)})
        
        # It should automatically duplicate to shape (44100, 2)
        assert player._stems["mono_stem"].shape == (44100, 2)


class TestMultiTrackPlayerPositions:

    def test_seek_updates_current_frame(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        
        player.seek(0.5)
        assert player._current_frame == 22050

    def test_seek_out_of_bounds(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        
        player.seek(5.0) # Past 1.0 second EOF
        assert player._current_frame == 44100
        
        player.seek(-1.0) # Before start
        assert player._current_frame == 0


class TestPlaybackFailedSignal:

    def test_play_emits_playback_failed_on_portaudio_error(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        messages: list[str] = []
        player.playback_failed.connect(lambda m: messages.append(m))
        with patch(
            "src.player.sd.OutputStream",
            side_effect=sd.PortAudioError("no device"),
        ):
            player.play()
        assert not player.is_playing
        assert len(messages) == 1
        assert "Preferences" in messages[0]


class TestMultiTrackPlayerMixing:
    """Test the math inside the audio callback without playing sound."""
    
    def test_audio_callback_sums_stems(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        
        player._is_playing = True
        outdata = np.zeros((100, 2), dtype=np.float32)
        
        # Manually trigger the callback
        player._audio_callback(outdata, 100, {}, sd.CallbackFlags())
        
        # V = 0.1, D = 0.2, B = 0.3. Sum should be 0.6.
        assert np.allclose(outdata, 0.6, atol=1e-4)
        assert player._current_frame == 100

    def test_audio_callback_respects_mute(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._is_playing = True
        
        player.set_mute("vocals", True)
        
        outdata = np.zeros((100, 2), dtype=np.float32)
        player._audio_callback(outdata, 100, {}, sd.CallbackFlags())
        
        # sum of D (0.2) + B (0.3) = 0.5
        assert np.allclose(outdata, 0.5, atol=1e-4)

    def test_audio_callback_respects_solo(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._is_playing = True
        
        player.set_solo("drums", True)
        
        outdata = np.zeros((100, 2), dtype=np.float32)
        player._audio_callback(outdata, 100, {}, sd.CallbackFlags())
        
        # Only D = 0.2 should play
        assert np.allclose(outdata, 0.2, atol=1e-4)
        
    def test_solo_overrides_mute(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._is_playing = True
        
        # If a stem is both muted AND soloed, solo takes precedence in most DAWs
        # or at least solo shuts down everything else. In our logic:
        # "If any stem is soloed, play soloed stems (ignoring mute)"
        player.set_mute("vocals", True)
        player.set_solo("vocals", True)
        
        outdata = np.zeros((100, 2), dtype=np.float32)
        player._audio_callback(outdata, 100, {}, sd.CallbackFlags())
        
        # Only V = 0.1 should play
        assert np.allclose(outdata, 0.1, atol=1e-4)

    def test_audio_callback_eof_raises_stop(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._is_playing = True
        
        # Seek right near the end (10 frames left)
        player.seek(1.0 - (10 / 44100))
        outdata = np.zeros((100, 2), dtype=np.float32)
        
        # Requesting 100 frames, but only 10 available
        with pytest.raises(sd.CallbackStop):
            player._audio_callback(outdata, 100, {}, sd.CallbackFlags())
            
        # The first 10 frames should be summed (0.6), the rest zeros
        assert np.allclose(outdata[:10], 0.6, atol=1e-4)
        assert np.allclose(outdata[10:], 0.0)
        assert not player.is_playing # Flag should be flipped to false


class TestMultiTrackPlayerVolume:
    """Test per-stem volume control."""

    def test_default_volume_is_1(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)

        assert player.get_volume("vocals") == 1.0
        assert player.get_volume("drums") == 1.0

    def test_set_volume_changes_gain(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)

        player.set_volume("vocals", 0.5)
        assert player.get_volume("vocals") == 0.5

    def test_set_volume_clamps_range(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)

        player.set_volume("vocals", -0.5)
        assert player.get_volume("vocals") == 0.0

        player.set_volume("vocals", 2.5)
        assert player.get_volume("vocals") == 2.0

    def test_volume_applied_in_callback(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._is_playing = True

        player.set_volume("vocals", 0.5)  # 0.1 * 0.5 = 0.05
        player.set_volume("drums", 0.0)   # 0.2 * 0.0 = 0.0
        # bass stays at 1.0: 0.3 * 1.0 = 0.3

        outdata = np.zeros((100, 2), dtype=np.float32)
        player._audio_callback(outdata, 100, {}, sd.CallbackFlags())

        # 0.05 + 0.0 + 0.3 = 0.35
        assert np.allclose(outdata, 0.35, atol=1e-4)

    def test_volume_with_mute(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._is_playing = True

        player.set_volume("vocals", 0.5)
        player.set_mute("vocals", True)

        outdata = np.zeros((100, 2), dtype=np.float32)
        player._audio_callback(outdata, 100, {}, sd.CallbackFlags())

        # Muted vocals: 0.0. Drums 0.2 + Bass 0.3 = 0.5
        assert np.allclose(outdata, 0.5, atol=1e-4)

    def test_volume_with_solo(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._is_playing = True

        player.set_volume("drums", 0.5)
        player.set_solo("drums", True)

        outdata = np.zeros((100, 2), dtype=np.float32)
        player._audio_callback(outdata, 100, {}, sd.CallbackFlags())

        # Only drums at half volume: 0.2 * 0.5 = 0.1
        assert np.allclose(outdata, 0.1, atol=1e-4)

    def test_load_stems_resets_volumes(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.set_volume("vocals", 0.5)

        # Reload — volumes should reset to 1.0
        player.load_stems(mock_stems)
        assert player.get_volume("vocals") == 1.0


class TestABLoop:
    """Test A-B loop functionality."""

    def test_loop_disabled_by_default(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        assert player.loop_a is None
        assert player.loop_b is None
        assert not player.looping

    def test_set_loop_points(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)

        player.set_loop_a(0.2)
        player.set_loop_b(0.8)
        assert player.loop_a == pytest.approx(0.2, abs=0.001)
        assert player.loop_b == pytest.approx(0.8, abs=0.001)

    def test_set_loop_a_after_b_swaps(self, mock_stems):
        """If A is set after B and A > B, they should swap."""
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)

        player.set_loop_b(0.3)
        player.set_loop_a(0.7)
        assert player.loop_a == pytest.approx(0.3, abs=0.001)
        assert player.loop_b == pytest.approx(0.7, abs=0.001)

    def test_clear_loop(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)

        player.set_loop_a(0.2)
        player.set_loop_b(0.8)
        player.set_looping(True)
        player.clear_loop()

        assert player.loop_a is None
        assert player.loop_b is None
        assert not player.looping

    def test_callback_wraps_at_loop_b(self, mock_stems):
        """When looping, playback should wrap from B back to A."""
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._is_playing = True

        # Set loop region: 0.0s to 0.5s (22050 frames)
        player.set_loop_a(0.0)
        player.set_loop_b(0.5)
        player.set_looping(True)

        # Seek near end of loop region (100 frames before loop_b)
        player.seek(0.5 - 100 / 44100)

        outdata = np.zeros((200, 2), dtype=np.float32)
        # Should NOT raise CallbackStop — loop wraps instead of EOF
        player._audio_callback(outdata, 200, {}, sd.CallbackFlags())

        # Should have wrapped back into the loop region
        assert player._current_frame < 22050  # Still within loop

    def test_callback_no_wrap_when_not_looping(self, mock_stems):
        """Without looping enabled, playback at EOF raises CallbackStop."""
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._is_playing = True

        player.set_loop_a(0.0)
        player.set_loop_b(0.5)
        # looping NOT enabled

        # Seek near end of track
        player.seek(1.0 - 10 / 44100)

        outdata = np.zeros((100, 2), dtype=np.float32)
        with pytest.raises(sd.CallbackStop):
            player._audio_callback(outdata, 100, {}, sd.CallbackFlags())

    def test_load_stems_clears_loop(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)

        player.set_loop_a(0.2)
        player.set_loop_b(0.8)
        player.set_looping(True)

        player.load_stems(mock_stems)
        assert player.loop_a is None
        assert player.loop_b is None
        assert not player.looping

    def test_zero_width_loop_does_not_deadlock(self, mock_stems):
        """A == B must not cause an infinite loop in the callback."""
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._is_playing = True

        # Set A and B to the exact same position (zero-width loop)
        player.set_loop_a(0.5)
        player.set_loop_b(0.5)
        player.set_looping(True)

        # Seek to that position
        player.seek(0.5)

        outdata = np.zeros((200, 2), dtype=np.float32)
        # Should complete without hanging -- looping is effectively ignored
        player._audio_callback(outdata, 200, {}, sd.CallbackFlags())

        # Playback should have advanced past the zero-width "loop"
        assert player._current_frame > 22050

    def test_loop_fills_output_buffer_correctly(self, mock_stems):
        """Even when wrapping, the entire output buffer should be filled."""
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._is_playing = True

        # Small loop: 0.0s to 0.01s (~441 frames)
        player.set_loop_a(0.0)
        player.set_loop_b(441 / 44100)
        player.set_looping(True)

        # Seek to 400 frames in — only 41 frames before wrap
        player._current_frame = 400

        outdata = np.zeros((200, 2), dtype=np.float32)
        player._audio_callback(outdata, 200, {}, sd.CallbackFlags())

        # Entire buffer should be non-zero (filled with stem data)
        assert np.all(outdata != 0.0)

    def test_stop_seeks_to_loop_a_when_looping(self, mock_stems):
        """Stop should place the playhead at A, not at the start of the song."""
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.set_loop_a(0.2)
        player.set_loop_b(0.8)
        player.set_looping(True)
        player.seek(0.5)
        player._is_playing = True

        player.stop()

        assert player.current_seconds == pytest.approx(0.2, abs=0.002)
        assert not player.is_playing

    def test_stop_seeks_to_zero_without_loop(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.seek(0.5)
        player._is_playing = True
        player.stop()
        assert player.current_seconds == pytest.approx(0.0, abs=0.001)

    def test_seek_clamps_before_loop_a_when_looping(self, mock_stems):
        """Scrubbing before the loop region snaps to loop A."""
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.set_loop_a(0.3)
        player.set_loop_b(0.7)
        player.set_looping(True)
        player.seek(0.1)
        assert player.current_seconds == pytest.approx(0.3, abs=0.002)

    def test_seek_clamps_at_or_after_loop_b_when_looping(self, mock_stems):
        """Scrubbing at or past B snaps to loop A."""
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.set_loop_a(0.3)
        player.set_loop_b(0.7)
        player.set_looping(True)
        player.seek(0.75)
        assert player.current_seconds == pytest.approx(0.3, abs=0.002)

    def test_seek_within_loop_unchanged_when_looping(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.set_loop_a(0.2)
        player.set_loop_b(0.8)
        player.set_looping(True)
        player.seek(0.5)
        assert player.current_seconds == pytest.approx(0.5, abs=0.002)


class TestRecordingArm:
    """Test recording arm/disarm logic."""

    def test_arm_sets_flag(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.arm_recording(True)
        assert player.recording_armed

    def test_disarm_clears_flag(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.arm_recording(True)
        player.arm_recording(False)
        assert not player.recording_armed

    def test_arm_rejected_without_stems(self):
        player = MultiTrackPlayer()
        player.arm_recording(True)
        assert not player.recording_armed

    def test_arm_rejected_at_non_1x_speed(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._playback_speed = 0.75
        player.arm_recording(True)
        assert not player.recording_armed

    def test_load_stems_clears_armed(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.arm_recording(True)
        player.load_stems(mock_stems)
        assert not player.recording_armed


class TestRecordingBuffer:
    """Test recording buffer allocation and capture."""

    def test_buffer_allocated_with_correct_shape(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._allocate_recording_buffer()
        assert player._recording_buffer is not None
        assert player._recording_buffer.shape == (44100, 2)
        assert np.all(player._recording_buffer == 0.0)

    def test_duplex_callback_captures_input(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._allocate_recording_buffer()
        player._recording = True
        player._is_playing = True

        indata = np.full((100, 2), 0.42, dtype=np.float32)
        outdata = np.zeros((100, 2), dtype=np.float32)

        player._full_duplex_callback(
            indata, outdata, 100, {}, sd.CallbackFlags()
        )

        assert np.allclose(
            player._recording_buffer[:100], 0.42, atol=1e-6
        )
        assert player._indata_capture is None

    def test_duplex_callback_skips_input_during_count_in(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._allocate_recording_buffer()
        player._recording = True
        player._is_playing = True
        player._count_in_remaining = 44100
        player._metronome_bpm = 120.0

        indata = np.full((100, 2), 0.99, dtype=np.float32)
        outdata = np.zeros((100, 2), dtype=np.float32)

        player._full_duplex_callback(
            indata, outdata, 100, {}, sd.CallbackFlags()
        )

        assert np.allclose(player._recording_buffer[:100], 0.0)

    def test_mono_input_duplicated_to_stereo(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._allocate_recording_buffer()
        player._recording = True
        player._is_playing = True

        indata = np.full((100, 1), 0.33, dtype=np.float32)
        outdata = np.zeros((100, 2), dtype=np.float32)

        player._full_duplex_callback(
            indata, outdata, 100, {}, sd.CallbackFlags()
        )

        assert np.allclose(
            player._recording_buffer[:100, 0], 0.33, atol=1e-6
        )
        assert np.allclose(
            player._recording_buffer[:100, 1], 0.33, atol=1e-6
        )


class TestRecordingLoopCapture:
    """Test that recording follows loop wraps correctly."""

    def test_recording_overwrites_same_region_on_loop(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._allocate_recording_buffer()
        player._recording = True
        player._is_playing = True

        player.set_loop_a(0.0)
        player.set_loop_b(200 / 44100)
        player.set_looping(True)

        indata_pass1 = np.full((200, 2), 0.1, dtype=np.float32)
        outdata = np.zeros((200, 2), dtype=np.float32)
        player._full_duplex_callback(
            indata_pass1, outdata, 200, {}, sd.CallbackFlags()
        )
        assert np.allclose(
            player._recording_buffer[:200], 0.1, atol=1e-6
        )

        indata_pass2 = np.full((200, 2), 0.9, dtype=np.float32)
        outdata2 = np.zeros((200, 2), dtype=np.float32)
        player._full_duplex_callback(
            indata_pass2, outdata2, 200, {}, sd.CallbackFlags()
        )
        assert np.allclose(
            player._recording_buffer[:200], 0.9, atol=1e-6
        )


class TestRecordingSave:
    """Test writing recording to disk."""

    def test_save_creates_wav(self, mock_stems, tmp_path):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._recording_buffer = np.full(
            (44100, 2), 0.5, dtype=np.float32
        )
        # Simulate input having been captured into the buffer (the
        # callback increments this; without it save_recording treats
        # the buffer as an untouched count-in remnant and skips it).
        player._recording_frames_captured = 44100

        song_dir = str(tmp_path / "song")
        os.makedirs(song_dir)
        path = player.save_recording(song_dir)

        assert path is not None
        assert os.path.isfile(path)
        assert "recording_take1.wav" in path

        data, sr = sf.read(path, dtype="float32")
        assert sr == 44100
        assert data.shape == (44100, 2)
        assert np.allclose(data, 0.5, atol=1e-4)

    def test_take_numbering_increments(self, tmp_path):
        song_dir = str(tmp_path / "song")
        os.makedirs(song_dir)
        sf.write(
            os.path.join(song_dir, "recording_take1.wav"),
            np.zeros((100, 2), dtype=np.float32),
            44100,
        )
        assert next_take_number(song_dir) == 2

    def test_save_returns_none_without_buffer(self, mock_stems, tmp_path):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        assert player.save_recording(str(tmp_path)) is None

    def test_latency_offset_shifts_buffer(self, mock_stems, tmp_path):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)

        buf = np.zeros((44100, 2), dtype=np.float32)
        buf[441:541] = 0.8
        player._recording_buffer = buf
        player._recording_frames_captured = 44100
        player.set_latency_offset_ms(10.0)

        song_dir = str(tmp_path / "song")
        os.makedirs(song_dir)
        path = player.save_recording(song_dir)

        data, _ = sf.read(path, dtype="float32")
        peak_pos = np.argmax(np.abs(data[:, 0]))
        assert peak_pos < 441

    def test_next_take_number_empty_dir(self, tmp_path):
        assert next_take_number(str(tmp_path)) == 1

    def test_next_take_number_multiple(self, tmp_path):
        for n in (1, 2, 5):
            sf.write(
                os.path.join(str(tmp_path), f"recording_take{n}.wav"),
                np.zeros((10, 2), dtype=np.float32),
                44100,
            )
        assert next_take_number(str(tmp_path)) == 6


class TestRecordingInputDevice:
    """Test input device configuration."""

    def test_set_input_device(self):
        player = MultiTrackPlayer()
        player.set_input_device(3)
        assert player._input_device == 3

    def test_set_input_device_none(self):
        player = MultiTrackPlayer()
        player.set_input_device(None)
        assert player._input_device is None

    def test_play_with_recording_creates_duplex_stream(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.arm_recording(True)

        with patch("src.player.sd.Stream") as mock_stream, \
             patch("src.player.sd.default") as mock_default, \
             patch("src.player.sd.query_devices") as mock_qd:
            mock_default.device = (0, 1)
            mock_qd.return_value = {"max_input_channels": 1}
            mock_instance = mock_stream.return_value
            mock_instance.start = lambda: None
            player.play()

        mock_stream.assert_called_once()
        call_kwargs = mock_stream.call_args[1]
        assert call_kwargs["channels"] == (1, 2)
        assert player._recording is True

    def test_play_without_recording_creates_output_stream(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)

        with patch("src.player.sd.OutputStream") as mock_stream:
            mock_instance = mock_stream.return_value
            mock_instance.start = lambda: None
            player.play()

        mock_stream.assert_called_once()
        assert player._recording is False


class TestMonoInputDevice:
    """Test mono microphone channel handling in duplex mode."""

    def test_mono_device_uses_1_input_channel(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.arm_recording(True)
        player.set_input_device(5)

        with patch("src.player.sd.Stream") as mock_stream, \
             patch("src.player.sd.default") as mock_default, \
             patch("src.player.sd.query_devices") as mock_qd:
            mock_default.device = (0, 1)
            mock_qd.return_value = {"max_input_channels": 1}
            mock_instance = mock_stream.return_value
            mock_instance.start = lambda: None
            player.play()

        call_kwargs = mock_stream.call_args[1]
        assert call_kwargs["channels"] == (1, 2)
        assert call_kwargs["device"][0] == 5

    def test_stereo_device_uses_2_input_channels(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.arm_recording(True)
        player.set_input_device(7)

        with patch("src.player.sd.Stream") as mock_stream, \
             patch("src.player.sd.default") as mock_default, \
             patch("src.player.sd.query_devices") as mock_qd:
            mock_default.device = (0, 1)
            mock_qd.return_value = {"max_input_channels": 4}
            mock_instance = mock_stream.return_value
            mock_instance.start = lambda: None
            player.play()

        call_kwargs = mock_stream.call_args[1]
        assert call_kwargs["channels"] == (2, 2)

    def test_query_devices_failure_defaults_to_1_channel(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.arm_recording(True)
        player.set_input_device(99)

        with patch("src.player.sd.Stream") as mock_stream, \
             patch("src.player.sd.default") as mock_default, \
             patch("src.player.sd.query_devices") as mock_qd:
            mock_default.device = (0, 1)
            mock_qd.side_effect = sd.PortAudioError("bad device")
            mock_instance = mock_stream.return_value
            mock_instance.start = lambda: None
            player.play()

        call_kwargs = mock_stream.call_args[1]
        assert call_kwargs["channels"] == (1, 2)


class TestStopOnlyFinalization:
    """Test that stop saves recordings but pause does not."""

    def test_pause_keeps_recording_buffer(self, mock_stems, tmp_path):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._recording_buffer = np.full(
            (44100, 2), 0.5, dtype=np.float32
        )
        # Simulate input having been captured into the buffer (the
        # callback increments this; without it save_recording treats
        # the buffer as an untouched count-in remnant and skips it).
        player._recording_frames_captured = 44100
        player._recording = True
        player._is_playing = True
        player.set_recording_song_dir(str(tmp_path))

        saved = []
        player.recording_saved.connect(lambda p: saved.append(p))

        player.pause()

        assert len(saved) == 0
        assert player._recording_buffer is not None

    def test_stop_saves_recording(self, mock_stems, tmp_path):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._recording_buffer = np.full(
            (44100, 2), 0.5, dtype=np.float32
        )
        # Simulate input having been captured into the buffer (the
        # callback increments this; without it save_recording treats
        # the buffer as an untouched count-in remnant and skips it).
        player._recording_frames_captured = 44100
        player._recording = True
        player._is_playing = True
        player.set_recording_song_dir(str(tmp_path))

        saved = []
        player.recording_saved.connect(lambda p: saved.append(p))

        player.stop()

        assert len(saved) == 1
        assert os.path.isfile(saved[0])
        assert player._recording_buffer is None

    def test_stop_without_buffer_is_safe(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._is_playing = True
        player.stop()
        assert not player.is_playing


class TestRecordingStemMethods:
    """Test add/remove recording stem encapsulation."""

    def test_add_recording_stem(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)

        longer_data = np.ones((88200, 2), dtype=np.float32) * 0.1
        player.add_recording_stem("recording_take1", longer_data)

        assert "recording_take1" in player._stems
        assert player._total_frames == 88200

    def test_add_mono_recording_stem(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)

        mono_data = np.ones((44100, 1), dtype=np.float32) * 0.3
        player.add_recording_stem("recording_take1", mono_data)

        assert player._stems["recording_take1"].shape == (44100, 2)

    def test_remove_recording_stem_recalculates_total(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)

        longer_data = np.ones((88200, 2), dtype=np.float32)
        player.add_recording_stem("recording_take1", longer_data)
        assert player._total_frames == 88200

        player.remove_recording_stem("recording_take1")
        assert player._total_frames == 44100
        assert "recording_take1" not in player._stems

    def test_remove_clamps_current_frame(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)

        longer_data = np.ones((88200, 2), dtype=np.float32)
        player.add_recording_stem("recording_take1", longer_data)
        player._current_frame = 80000

        player.remove_recording_stem("recording_take1")
        assert player._current_frame <= player._total_frames

    def test_remove_nonexistent_stem_is_safe(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.remove_recording_stem("does_not_exist")
        assert player._total_frames == 44100


class TestCountInAtAnyPosition:
    """Test that count-in fires at any play position, not just boundaries."""

    def test_count_in_at_mid_song_position(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.set_count_in_enabled(True)
        player.set_count_in_beats(4)
        player.set_metronome_bpm(120.0)

        player.seek(0.5)
        assert player._current_frame > 0

        with patch("src.player.sd.OutputStream") as mock_stream:
            mock_instance = mock_stream.return_value
            mock_instance.start = lambda: None
            player.play()

        assert player._count_in_remaining > 0

    def test_no_count_in_on_device_switch(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.set_count_in_enabled(True)
        player.set_count_in_beats(4)
        player.set_metronome_bpm(120.0)

        with patch("src.player.sd.OutputStream") as mock_stream:
            mock_instance = mock_stream.return_value
            mock_instance.start = lambda: None
            mock_instance.stop = lambda: None
            mock_instance.close = lambda: None
            player.play()

        player._count_in_remaining = 0

        with patch("src.player.sd.OutputStream") as mock_stream:
            mock_instance = mock_stream.return_value
            mock_instance.start = lambda: None
            player.set_output_device(None)

        assert player._count_in_remaining == 0


class TestNudgeStem:
    """Tests for post-recording track nudge."""

    def test_nudge_positive_shifts_later(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        original = player._stems["vocals"].copy()

        player.nudge_stem("vocals", 10.0)  # +10ms

        offset_frames = int(10.0 / 1000.0 * 44100)
        np.testing.assert_array_equal(
            player._stems["vocals"][:offset_frames],
            np.zeros((offset_frames, 2), dtype=np.float32),
        )
        np.testing.assert_array_equal(
            player._stems["vocals"][offset_frames:],
            original[:-offset_frames],
        )

    def test_nudge_negative_shifts_earlier(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        original = player._stems["vocals"].copy()

        player.nudge_stem("vocals", -10.0)  # -10ms

        offset_frames = int(10.0 / 1000.0 * 44100)
        np.testing.assert_array_equal(
            player._stems["vocals"][:-offset_frames],
            original[offset_frames:],
        )
        np.testing.assert_array_equal(
            player._stems["vocals"][-offset_frames:],
            np.zeros((offset_frames, 2), dtype=np.float32),
        )

    def test_nudge_zero_is_noop(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        original = player._stems["vocals"].copy()

        player.nudge_stem("vocals", 0.0)

        np.testing.assert_array_equal(player._stems["vocals"], original)

    def test_nudge_clamped_to_200ms(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)

        player.nudge_stem("vocals", 500.0)
        assert player.get_nudge_ms("vocals") == 200.0

        player.nudge_stem("vocals", -500.0)
        assert player.get_nudge_ms("vocals") == -200.0

    def test_nudge_nonexistent_stem_is_noop(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)

        player.nudge_stem("nonexistent", 10.0)
        assert player.get_nudge_ms("nonexistent") == 0.0

    def test_get_nudge_default_zero(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        assert player.get_nudge_ms("vocals") == 0.0

    def test_nudge_cleared_on_load(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.nudge_stem("vocals", 10.0)

        player.load_stems(mock_stems)
        assert player.get_nudge_ms("vocals") == 0.0

    def test_nudge_incremental(self, mock_stems):
        """Nudging from 50ms to 100ms applies only the +50ms delta."""
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)

        player.nudge_stem("vocals", 50.0)

        player.nudge_stem("vocals", 100.0)
        after_100 = player._stems["vocals"].copy()

        total_zeroed = int(100.0 / 1000.0 * 44100)
        np.testing.assert_array_equal(
            after_100[:total_zeroed],
            np.zeros((total_zeroed, 2), dtype=np.float32),
        )
        assert player.get_nudge_ms("vocals") == 100.0

    def test_remove_recording_clears_nudge(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        rec = np.zeros((44100, 2), dtype=np.float32)
        player.add_recording_stem("take1", rec)
        player.nudge_stem("take1", 10.0)

        player.remove_recording_stem("take1")
        assert player.get_nudge_ms("take1") == 0.0


# ---------------------------------------------------------------------------
# Chord sequence
# ---------------------------------------------------------------------------

class TestChordSequence:
    def test_default_empty(self):
        player = MultiTrackPlayer()
        assert player.chord_sequence == []
        assert player.chord_at(0) == ""

    def test_set_chord_sequence(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        chords = [(0.0, "Am"), (2.3, "G"), (3.8, "C")]
        player.set_chord_sequence(chords)
        assert len(player.chord_sequence) == 3
        assert player.chord_sequence[0] == (0.0, "Am")

    def test_chord_at_returns_correct_chord(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        chords = [(0.0, "Am"), (0.5, "G")]
        player.set_chord_sequence(chords)
        sr = player.sample_rate
        # Frame at t=0.25s should be in "Am" region.
        assert player.chord_at(int(0.25 * sr)) == "Am"
        # Frame at t=0.75s should be in "G" region.
        assert player.chord_at(int(0.75 * sr)) == "G"

    def test_chord_at_before_first_onset(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        chords = [(1.0, "Am")]
        player.set_chord_sequence(chords)
        # Before the first chord onset, should return empty.
        assert player.chord_at(0) == ""

    def test_chord_at_empty_sequence(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.set_chord_sequence([])
        assert player.chord_at(22050) == ""

    def test_load_stems_clears_chords(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.set_chord_sequence([(0.0, "Am")])
        assert len(player.chord_sequence) == 1
        player.load_stems(mock_stems)
        assert player.chord_sequence == []

    def test_chord_at_uses_song_time_at_any_speed(self, mock_stems):
        """Speed is applied live, so the playhead is in song frames."""
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.set_chord_sequence([(0.0, "Am"), (0.5, "G")])
        sr = player.sample_rate
        player._playback_speed = 0.5
        assert player.chord_at(int(0.25 * sr)) == "Am"
        assert player.chord_at(int(0.75 * sr)) == "G"


class TestSections:
    """Song sections are kept with the song's other analysis (#133)."""

    def test_default_is_not_analysed(self):
        """None until analysed; [] means analysed and none found."""
        assert MultiTrackPlayer().sections is None

    def test_set_sections(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.set_sections([(0, 2, "A"), (2, 4.5, "B")])
        assert player.sections == [(0.0, 2.0, "A"), (2.0, 4.5, "B")]

    def test_load_stems_and_unload_clear_sections(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.set_sections([(0.0, 2.0, "A")])
        player.load_stems(mock_stems)
        assert player.sections is None
        player.set_sections([(0.0, 2.0, "A")])
        player.unload()
        assert player.sections is None
        player.set_sections(None)
        assert player.sections is None

    def test_default_master_volume_is_unity(self):
        player = MultiTrackPlayer()
        assert player.master_volume == 1.0

    def test_set_master_volume(self):
        player = MultiTrackPlayer()
        player.set_master_volume(0.5)
        assert player.master_volume == 0.5

    def test_master_volume_clamps_below_zero(self):
        player = MultiTrackPlayer()
        player.set_master_volume(-0.5)
        assert player.master_volume == 0.0

    def test_master_volume_clamps_above_two(self):
        player = MultiTrackPlayer()
        player.set_master_volume(5.0)
        assert player.master_volume == 2.0

    def test_master_volume_accepts_boundary_values(self):
        player = MultiTrackPlayer()
        player.set_master_volume(0.0)
        assert player.master_volume == 0.0
        player.set_master_volume(2.0)
        assert player.master_volume == 2.0


class TestCallbackSafety:
    """Regressions for GUI-thread mutations racing the audio callback."""

    def _playing_player(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._is_playing = True
        return player

    def test_new_recording_take_is_audible_without_mute_toggle(
        self, mock_stems,
    ):
        """add_recording_stem must invalidate the active-stems cache.

        The callback builds the cache on first playback; recording
        requires playback, so the cache always exists before the take
        lands. Without invalidation the take mixed at gain 0 -- visible
        in the mixer but silent -- until any mute/solo was toggled.
        """
        player = self._playing_player(mock_stems)
        outdata = np.zeros((100, 2), dtype=np.float32)
        player._audio_callback(outdata, 100, {}, sd.CallbackFlags())
        assert player._active_stems_cache is not None

        take = np.ones((44100, 2), dtype=np.float32) * 0.05
        player.add_recording_stem("recording_take1", take)

        outdata = np.zeros((100, 2), dtype=np.float32)
        player._audio_callback(outdata, 100, {}, sd.CallbackFlags())
        # 0.1 + 0.2 + 0.3 + 0.05 -- the take is mixed in.
        assert np.allclose(outdata, 0.65, atol=1e-3)

    def test_remove_recording_stem_invalidates_cache(self, mock_stems):
        player = self._playing_player(mock_stems)
        take = np.ones((44100, 2), dtype=np.float32) * 0.05
        player.add_recording_stem("recording_take1", take)
        outdata = np.zeros((100, 2), dtype=np.float32)
        player._audio_callback(outdata, 100, {}, sd.CallbackFlags())

        player.remove_recording_stem("recording_take1")
        assert player._active_stems_cache is None

    def test_recording_stem_mutations_replace_stems_dict(self, mock_stems):
        """Copy-on-write: the callback may be iterating the old dict on
        the PortAudio thread, so mutations must swap in a new dict
        instead of popping/inserting in place."""
        player = self._playing_player(mock_stems)
        take = np.ones((44100, 2), dtype=np.float32) * 0.05

        before = player._stems
        player.add_recording_stem("recording_take1", take)
        assert player._stems is not before

        before = player._stems
        player.remove_recording_stem("recording_take1")
        assert player._stems is not before

    def test_callback_survives_inconsistent_loop_state(self, mock_stems):
        """clear_loop() can null the loop frames between the callback's
        reads; the callback snapshots them once so a mid-block clear
        cannot produce None arithmetic."""
        player = self._playing_player(mock_stems)
        player._looping = True
        player._loop_a_frame = None
        player._loop_b_frame = None
        outdata = np.zeros((100, 2), dtype=np.float32)
        player._audio_callback(outdata, 100, {}, sd.CallbackFlags())
        assert player._current_frame == 100


class TestEmptyTakeGuard:
    """stop() used to save a full-length all-zeros WAV when playback was
    stopped before any input was captured (e.g. during count-in),
    silently consuming one of the take slots."""

    def test_save_skipped_when_no_frames_captured(
        self, tmp_path, mock_stems,
    ):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._allocate_recording_buffer()

        path = player.save_recording(str(tmp_path))

        assert path is None
        assert player._recording_buffer is None
        assert list(tmp_path.glob("*.wav")) == []

    def test_save_proceeds_when_frames_captured(self, tmp_path, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._allocate_recording_buffer()
        player._recording_buffer[:100] = 0.5
        player._recording_frames_captured = 100

        path = player.save_recording(str(tmp_path))

        assert path is not None
        assert os.path.isfile(path)

    def test_allocate_resets_captured_counter(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._recording_frames_captured = 500
        player._allocate_recording_buffer()
        assert player._recording_frames_captured == 0


class TestTransformGuardsDuringRecording:
    """Speed/pitch changes are refused mid-recording: the render swap
    rescales the playhead while the duplex stream keeps writing input
    at the old positions, scrambling the take."""

    def test_set_speed_refused_while_recording(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._recording = True
        player.set_speed(0.5)
        assert player.speed == 1.0

    def test_set_pitch_refused_while_recording(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._recording = True
        player.set_pitch(3)
        assert player.pitch_semitones == 0


class TestUnload:
    """Close Song must leave the player truly empty -- previously only
    the UI cleared, and Space kept playing the invisible song."""

    def test_unload_clears_stems_and_state(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._loop_a_frame = 100
        player._loop_b_frame = 200
        player._looping = True
        player._pitch_semitones = 3

        player.unload()

        assert not player.has_stems
        assert player._total_frames == 0
        assert player._current_frame == 0
        assert player.pitch_semitones == 0
        assert player._loop_a_frame is None
        assert not player._looping

    def test_unload_on_empty_player_is_safe(self):
        player = MultiTrackPlayer()
        player.unload()
        assert not player.has_stems


class TestOutputDeviceLoss:
    """Mid-playback output device disconnection pauses and reports failure."""

    @pytest.fixture(autouse=True)
    def _ensure_qt_app(self, app):
        return app

    def test_output_device_disconnect_via_finished_callback_pauses_and_emits_playback_failed(
        self, mock_stems,
    ):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        states: list[bool] = []
        finished: list[bool] = []
        failed: list[str] = []
        player.state_changed.connect(states.append)
        player.play_finished.connect(lambda: finished.append(True))
        player.playback_failed.connect(failed.append)

        with patch("src.player.sd.OutputStream") as mock_out:
            mock_stream = mock_out.return_value
            mock_stream.active = True
            player.play()
            finished_callback = mock_out.call_args.kwargs["finished_callback"]
            assert callable(finished_callback)

            finished_callback()
            player._emit_position()

        assert player.is_playing is False
        assert False in states
        assert finished == []
        assert failed == ["Audio device disconnected."]

    def test_output_device_disconnect_via_inactive_stream_pauses_and_emits_playback_failed(
        self, mock_stems,
    ):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        finished: list[bool] = []
        failed: list[str] = []
        player.play_finished.connect(lambda: finished.append(True))
        player.playback_failed.connect(failed.append)

        with patch("src.player.sd.OutputStream") as mock_out:
            mock_stream = mock_out.return_value
            mock_stream.active = True
            player.play()
            mock_stream.active = False
            player._emit_position()

        assert player.is_playing is False
        assert finished == []
        assert failed == ["Audio device disconnected."]

    def test_output_device_disconnect_during_recording_preserves_unsaved_take(
        self, mock_stems, tmp_path,
    ):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.set_recording_song_dir(str(tmp_path))
        player.arm_recording(True)
        finished: list[bool] = []
        failed: list[str] = []
        player.play_finished.connect(lambda: finished.append(True))
        player.playback_failed.connect(failed.append)

        with patch("src.player.sd.Stream") as mock_stream_cls, \
             patch("src.player.sd.default") as mock_default, \
             patch("src.player.sd.query_devices") as mock_qd:
            mock_default.device = (0, 1)
            mock_qd.return_value = {"max_input_channels": 2}
            mock_stream = mock_stream_cls.return_value
            mock_stream.active = True
            player.play()
            finished_callback = mock_stream_cls.call_args.kwargs["finished_callback"]
            assert callable(finished_callback)

            indata = np.ones((512, 2), dtype=np.float32) * 0.25
            outdata = np.zeros((512, 2), dtype=np.float32)
            player._full_duplex_callback(indata, outdata, 512, {}, sd.CallbackFlags())
            assert player.is_recording is True
            assert player._recording_frames_captured == 512

            finished_callback()
            player._emit_position()

        assert player.is_playing is False
        assert player.is_recording is False
        assert player.has_unsaved_take is True
        assert finished == []
        assert failed == ["Audio device disconnected."]

    def test_normal_eof_including_exact_block_boundary_emits_play_finished_not_disconnect(
        self,
    ):
        player = MultiTrackPlayer()
        player.apply_loaded_stems(
            {"vocals": np.ones((512, 2), dtype=np.float32) * 0.1},
            44100,
        )
        finished: list[bool] = []
        failed: list[str] = []
        player.play_finished.connect(lambda: finished.append(True))
        player.playback_failed.connect(failed.append)

        with patch("src.player.sd.OutputStream") as mock_out:
            mock_stream = mock_out.return_value
            mock_stream.active = True
            player.play()
            finished_callback = mock_out.call_args.kwargs["finished_callback"]

            outdata = np.zeros((512, 2), dtype=np.float32)
            player._audio_callback(outdata, 512, {}, sd.CallbackFlags())
            assert player._current_frame == 512
            with pytest.raises(sd.CallbackStop):
                player._audio_callback(outdata, 512, {}, sd.CallbackFlags())

            mock_stream.active = False
            finished_callback()
            player._emit_position()

        assert player.is_playing is False
        assert len(finished) == 1
        assert failed == []

    def test_pause_ignores_portaudio_error_from_disconnected_stream(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        states: list[bool] = []
        player.state_changed.connect(states.append)

        with patch("src.player.sd.OutputStream") as mock_out:
            mock_stream = mock_out.return_value
            mock_stream.active = True
            mock_stream.stop.side_effect = sd.PortAudioError("Device unavailable")
            mock_stream.close.side_effect = sd.PortAudioError("Device unavailable")
            player.play()
            player.pause()

        assert player.is_playing is False
        assert player._stream is None
        assert False in states

    def test_callback_status_flags_logged_on_gui_timer_tick(
        self, mock_stems, caplog,
    ):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)

        with patch("src.player.sd.OutputStream") as mock_out:
            mock_stream = mock_out.return_value
            mock_stream.active = True
            player.play()
            status = sd.CallbackFlags()
            status.output_underflow = True
            outdata = np.zeros((100, 2), dtype=np.float32)
            with caplog.at_level(logging.DEBUG, logger="stemma"):
                player._audio_callback(outdata, 100, {}, status)
                player._emit_position()
            player.pause()

        assert "PortAudio callback status" in caplog.text
        assert player._pending_status is None

    def test_output_device_disconnect_when_stream_active_raises_portaudio_error(
        self, mock_stems,
    ):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        finished: list[bool] = []
        failed: list[str] = []
        player.play_finished.connect(lambda: finished.append(True))
        player.playback_failed.connect(failed.append)

        with patch("src.player.sd.OutputStream") as mock_out:
            mock_stream = mock_out.return_value
            mock_stream.active = True
            player.play()
            type(mock_stream).active = PropertyMock(
                side_effect=sd.PortAudioError("Invalid stream"),
            )
            player._emit_position()

        assert player.is_playing is False
        assert finished == []
        assert failed == ["Audio device disconnected."]

    def test_play_sets_is_playing_and_arms_count_in_before_stream_start(
        self, mock_stems,
    ):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.set_count_in_enabled(True)
        player.set_count_in_beats(1)
        player.set_metronome_bpm(120.0)
        failed: list[str] = []
        player.playback_failed.connect(failed.append)

        with patch("src.player.sd.OutputStream") as mock_out:
            mock_stream = mock_out.return_value
            mock_stream.active = True

            def _run_immediate_callback():
                outdata = np.zeros((100, 2), dtype=np.float32)
                player._audio_callback(outdata, 100, {}, sd.CallbackFlags())

            mock_stream.start.side_effect = _run_immediate_callback
            player.play()
            player._emit_position()
            assert player.counting_in is True
            player.pause()

        assert failed == []


class TestPanAndEq:
    """Per-stem pan and EQ in the live mix (#310)."""

    def _callback(self, player, frames=100):
        outdata = np.zeros((frames, 2), dtype=np.float32)
        player._audio_callback(outdata, frames, {}, sd.CallbackFlags())
        return outdata

    def test_pan_is_a_balance_in_the_callback(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._is_playing = True
        player.set_solo("bass", True)  # 0.3 on both channels
        player.set_pan("bass", -0.5)
        out = self._callback(player)
        # The first block ramps from centre; the next is settled.
        out = self._callback(player)
        assert np.allclose(out[:, 0], 0.3, atol=1e-4)
        assert np.allclose(out[:, 1], 0.15, atol=1e-4)

    def test_a_pan_change_ramps(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._is_playing = True
        player.set_solo("bass", True)
        self._callback(player)
        player.set_pan("bass", 1.0)
        out = self._callback(player, 441)
        assert out[0, 0] == pytest.approx(0.3, abs=1e-3)
        assert out[-1, 0] == pytest.approx(0.0, abs=1e-3)
        assert np.all(np.diff(out[:, 0]) <= 1e-6)

    def test_pan_is_clamped_and_centre_is_forgotten(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.set_pan("vocals", 5.0)
        assert player.get_pan("vocals") == 1.0
        player.set_pan("vocals", 0.0)
        assert player.pans == {}

    def test_eq_filters_the_stem_and_glides_back_to_flat(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player._is_playing = True
        player.set_solo("bass", True)
        # A DC signal through a low shelf at -12 dB settles at a quarter.
        player.set_eq("bass", StemEq(low=-12.0))
        out = np.concatenate([self._callback(player, 4096) for _ in range(4)])
        assert out[-1, 0] == pytest.approx(0.3 * 10 ** (-12 / 20), rel=0.02)
        assert player.eqs == {"bass": StemEq(low=-12.0)}
        player.set_eq("bass", StemEq())
        assert player.eqs == {}
        # The glide back takes about 70 ms; then the stem is untouched.
        for _ in range(4):
            self._callback(player, 4096)
        assert player._applied_filters["bass"].is_flat
        assert np.allclose(self._callback(player), 0.3, atol=1e-4)

    def test_load_stems_resets_pan_and_eq(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        player.set_pan("vocals", 0.5)
        player.set_eq("vocals", StemEq(high=3.0))
        player.load_stems(mock_stems)
        assert player.pans == {} and player.eqs == {}
        assert player._applied_filters == {}

    def test_remove_recording_stem_clears_its_eq_filter(self, mock_stems):
        player = MultiTrackPlayer()
        player.load_stems(mock_stems)
        take = np.zeros((4410, 2), dtype=np.float32)
        player.add_recording_stem("recording_take1", take)
        player._is_playing = True
        player.set_eq("recording_take1", StemEq(low=6.0))
        self._callback(player, 512)
        assert "recording_take1" in player._applied_filters
        player.remove_recording_stem("recording_take1")
        assert "recording_take1" not in player._applied_filters
        assert "recording_take1" not in player.eqs
        assert "recording_take1" not in player.pans

    @pytest.mark.parametrize("first, then", [
        # Reset and double-click send a flat EQ after a boost.
        (StemEq(low=12.0), StemEq()),
        # The first move on a stem that never had a filter.
        (None, StemEq(low=12.0)),
        (None, StemEq(low=4.0)),
    ])
    def test_eq_changes_do_not_click(self, tmp_path, first, then):
        t = np.arange(44100) / 44100
        tone = 0.25 * np.sin(2 * np.pi * 80 * t)
        path = tmp_path / "bass.wav"
        sf.write(str(path), np.stack([tone, tone], axis=1), 44100)
        player = MultiTrackPlayer()
        player.load_stems({"bass": str(path)})
        player._is_playing = True
        if first is not None:
            player.set_eq("bass", first)
        before = np.concatenate([self._callback(player, 512) for _ in range(30)])
        player.set_eq("bass", then)
        after = np.concatenate([self._callback(player, 512) for _ in range(10)])
        joined = np.concatenate([before, after])[:, 0]
        assert click_db(joined, len(before), 4410, 44100) < CLICK_LIMIT_DB

    def test_each_read_path_keeps_its_own_filter_state(self, mock_stems):
        """A stretcher primed elsewhere in the song must not disturb the
        direct path's filter."""
        def direct_run(interleave):
            player = MultiTrackPlayer()
            player.load_stems(mock_stems)
            player._is_playing = True
            player.set_solo("bass", True)
            player.set_eq("bass", StemEq(low=6.0, high=-6.0))
            other = _SourceReader(player, None, 30000)
            out = []
            for _ in range(6):
                out.append(self._callback(player, 256))
                if interleave:
                    other(256)
            return np.concatenate(out)

        assert np.allclose(direct_run(False), direct_run(True))
