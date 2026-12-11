"""Tests for scripts/check_glibc_floor.py."""

import scripts.check_glibc_floor as glibc_script

_OBJDUMP = """
0000000000000000      DF *UND*  0000000000000000 (GLIBC_2.2.5) malloc
0000000000000000      DF *UND*  0000000000000000 (GLIBC_2.34) pthread_create
0000000000000000      DF *UND*  0000000000000000 (GLIBCXX_3.4.30) _ZNSt6thread
0000000000000000      DF *UND*  0000000000000000 (GLIBC_2.35) hypot
"""


def test_glibc_versions_reads_symbol_versions():
    assert glibc_script.glibc_versions(_OBJDUMP) == {
        (2, 2, 5), (2, 34), (2, 35),
    }


def test_versions_compare_numerically():
    assert glibc_script.parse_version("2.35") > (2, 4)
    assert glibc_script.format_version((2, 2, 5)) == "2.2.5"


def _tree(tmp_path):
    (tmp_path / "lib").mkdir()
    (tmp_path / "stemma").write_bytes(b"\x7fELF old")
    (tmp_path / "lib" / "libnew.so").write_bytes(b"\x7fELF new")
    (tmp_path / "base_library.zip").write_bytes(b"PK not elf")
    return {
        "stemma": "(GLIBC_2.17) memcpy",
        "libnew.so": "(GLIBC_2.38) __isoc23_strtol",
    }


def test_only_elf_files_are_read(tmp_path):
    _tree(tmp_path)
    assert [p.name for p in glibc_script.elf_files(tmp_path)] == [
        "libnew.so", "stemma",
    ]


def test_too_new_names_the_offending_file(tmp_path):
    symbols = _tree(tmp_path)
    offenders = glibc_script.too_new(
        tmp_path, (2, 35), read=lambda path: symbols[path.name],
    )
    assert offenders == {tmp_path / "lib" / "libnew.so": (2, 38)}
    assert glibc_script.too_new(
        tmp_path, (2, 38), read=lambda path: symbols[path.name],
    ) == {}


def test_main_fails_above_the_floor(tmp_path, monkeypatch, capsys):
    symbols = _tree(tmp_path)
    monkeypatch.setattr(glibc_script, "dynamic_symbols",
                        lambda path: symbols[path.name])
    assert glibc_script.main([str(tmp_path), "--max", "2.35"]) == 1
    assert "needs glibc 2.38, above 2.35" in capsys.readouterr().out
    assert glibc_script.main([str(tmp_path), "--max", "2.38"]) == 0


def test_main_rejects_a_missing_directory(tmp_path):
    assert glibc_script.main([str(tmp_path / "missing")]) == 1
