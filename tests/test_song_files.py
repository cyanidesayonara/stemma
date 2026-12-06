"""Tests for finding a song's stem and take files (src/song_files.py)."""

from src.song_files import song_stem_paths, source_stem_paths


def _touch(path):
    path.write_bytes(b"")
    return str(path)


def test_stems_come_in_display_order(tmp_path):
    for name in ("other", "vocals", "bass", "drums"):
        _touch(tmp_path / f"{name}.wav")
    _touch(tmp_path / "original.mp3")
    assert list(source_stem_paths(str(tmp_path))) == [
        "vocals", "drums", "bass", "other",
    ]


def test_takes_follow_the_stems_in_order(tmp_path):
    _touch(tmp_path / "vocals.wav")
    _touch(tmp_path / "recording_take2.wav")
    _touch(tmp_path / "recording_take1.wav")
    paths = song_stem_paths(str(tmp_path))
    assert list(paths) == ["vocals", "recording_take1", "recording_take2"]
    assert paths["vocals"] == str(tmp_path / "vocals.wav")


def test_takes_alone_are_not_a_song(tmp_path):
    _touch(tmp_path / "recording_take1.wav")
    assert song_stem_paths(str(tmp_path)) == {}
    assert song_stem_paths(str(tmp_path / "missing")) == {}

