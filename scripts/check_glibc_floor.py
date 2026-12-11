"""Fail when the frozen Linux build needs a newer glibc than it promises.

An AppImage runs only where the host glibc is at least the newest
``GLIBC_x.y`` symbol version any bundled ELF file references. The release
job builds on ubuntu-22.04 (glibc 2.35) so the AppImage runs on Ubuntu
22.04 and Debian 12; this check keeps a newer runner, wheel, or bundled
system library from raising that floor unnoticed.

    python scripts/check_glibc_floor.py dist/stemma [--max 2.35]

Needs ``objdump`` (binutils), which the hosted Ubuntu runners have.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_MAX = "2.35"
_GLIBC = re.compile(r"\bGLIBC_(\d+)\.(\d+)(?:\.(\d+))?\b")
_ELF_MAGIC = b"\x7fELF"


def glibc_versions(objdump_text: str) -> set[tuple[int, ...]]:
    """Every GLIBC_x.y[.z] version named in ``objdump -T`` output."""
    return {
        tuple(int(part) for part in match.groups() if part is not None)
        for match in _GLIBC.finditer(objdump_text)
    }


def parse_version(text: str) -> tuple[int, ...]:
    """``"2.35"`` as ``(2, 35)``."""
    return tuple(int(part) for part in text.split("."))


def format_version(version: tuple[int, ...]) -> str:
    """``(2, 35)`` as ``"2.35"``."""
    return ".".join(str(part) for part in version)


def elf_files(root: Path) -> list[Path]:
    """Regular files under *root* that start with the ELF magic number."""
    found = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            with path.open("rb") as handle:
                if handle.read(4) == _ELF_MAGIC:
                    found.append(path)
    return found


def dynamic_symbols(path: Path) -> str:
    """``objdump -T`` output for *path* (empty for a static file)."""
    result = subprocess.run(
        ["objdump", "-T", str(path)],
        capture_output=True, text=True, check=False,
    )
    return result.stdout


def too_new(root: Path, maximum: tuple[int, ...],
            read=None) -> dict[Path, tuple[int, ...]]:
    """Files under *root* whose newest glibc requirement exceeds *maximum*.

    *read* defaults to dynamic_symbols, looked up at call time.
    """
    offenders = {}
    for path in elf_files(root):
        versions = glibc_versions((read or dynamic_symbols)(path))
        newest = max(versions, default=())
        if newest > maximum:
            offenders[path] = newest
    return offenders


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, help="frozen build directory")
    parser.add_argument("--max", default=DEFAULT_MAX,
                        help=f"newest glibc allowed (default: {DEFAULT_MAX})")
    args = parser.parse_args(argv)

    if not args.root.is_dir():
        print(f"{args.root} is not a directory", file=sys.stderr)
        return 1
    maximum = parse_version(args.max)
    offenders = too_new(args.root, maximum)
    if offenders:
        for path, version in offenders.items():
            print(f"::error title=glibc floor::{path} needs glibc "
                  f"{format_version(version)}, above {args.max}")
        return 1
    print(f"Every ELF file under {args.root} runs on glibc {args.max}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
