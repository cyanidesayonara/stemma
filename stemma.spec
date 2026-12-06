# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for stemma -- one-folder desktop build.

One-folder mode eliminates the 3-5 second extraction delay that one-file
mode incurs on every launch.  The output folder is zipped/MSIX-packaged on
Windows and bundled into an AppImage on Linux.
"""

import os
import sys

from PyInstaller.utils.hooks import collect_all

block_cipher = None

# -- Collect runtime data, binaries, and hidden imports for key packages ------

ort_datas, ort_binaries, ort_hiddenimports = collect_all("onnxruntime")
sd_datas, sd_binaries, sd_hiddenimports = collect_all("sounddevice")
if sys.platform == "win32":
    sd2_datas, sd2_binaries, sd2_hiddenimports = collect_all("_sounddevice_data")
else:
    sd2_datas, sd2_binaries, sd2_hiddenimports = [], [], []
ffmpeg_datas, ffmpeg_binaries, ffmpeg_hiddenimports = collect_all(
    "imageio_ffmpeg"
)
ejs_datas, ejs_binaries, ejs_hiddenimports = collect_all("yt_dlp_ejs")
svg_datas, svg_binaries, svg_hiddenimports = collect_all("PySide6.QtSvg")
# QtMultimedia needs its backend DLLs and plugins, not just the Python
# binding: a bare hiddenimport left the module unimportable at runtime.
mm_datas, mm_binaries, mm_hiddenimports = collect_all(
    "PySide6.QtMultimedia"
)
# The terminal UI (--tui) ships in the Linux build, which is started from a
# terminal; the windowed Windows exe has none. Textual loads its widgets
# lazily and reads its version from package metadata, so collect it whole.
if sys.platform == "win32":
    tui_datas, tui_binaries, tui_hiddenimports = [], [], []
else:
    tui_datas, tui_binaries, tui_hiddenimports = collect_all("textual")
    _d, _b, _h = collect_all("rich")
    tui_datas += _d
    tui_binaries += _b
    tui_hiddenimports += _h
_qjs_name = "qjs.exe" if sys.platform == "win32" else "qjs"
_qjs_exe = os.path.join("build", "js-runtime", _qjs_name)
if not os.path.isfile(_qjs_exe):
    raise FileNotFoundError(
        f"Bundled JS runtime not found at {_qjs_exe}. "
        "Run 'python scripts/fetch_js_runtime.py' first."
    )
qjs_binaries = [(_qjs_exe, "js_runtime")]

# -- Analysis -----------------------------------------------------------------

a = Analysis(
    ["main.py"],
    pathex=[],
    binaries=(
        ort_binaries
        + sd_binaries
        + sd2_binaries
        + ffmpeg_binaries
        + ejs_binaries
        + qjs_binaries
        + svg_binaries
        + mm_binaries
        + tui_binaries
    ),
    datas=[
        ("assets/icons", "assets/icons"),
        ("assets/audio", "assets/audio"),
    ]
    + ort_datas
    + sd_datas
    + sd2_datas
    + ffmpeg_datas
    + ejs_datas
    + svg_datas
    + mm_datas
    + tui_datas,
    hiddenimports=[
        "onnxruntime",
        "lameenc",
        "sounddevice",
        *(["_sounddevice_data"] if sys.platform == "win32" else []),
        "imageio_ffmpeg",
        "yt_dlp_ejs",
        "PySide6.QtSvg",
        "PySide6.QtMultimedia",
        "sklearn.utils._typedefs",
        "sklearn.neighbors._typedefs",
        "sklearn.neighbors._partition_nodes",
        "scipy.signal",
        "scipy._lib.messagestream",
    ]
    + ort_hiddenimports
    + sd_hiddenimports
    + sd2_hiddenimports
    + ffmpeg_hiddenimports
    + ejs_hiddenimports
    + svg_hiddenimports
    + mm_hiddenimports
    + tui_hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "PySide6.QtWebEngine",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtQuick",
        "PySide6.QtQml",
        "PySide6.Qt3DCore",
        "PySide6.Qt3DRender",
        "PySide6.QtNetwork",
        "tkinter",
        "matplotlib",
        "IPython",
        "jupyter",
        "pytest",
        # Windows: no terminal UI in a windowed exe (see tui_datas above).
        # A dev venv has textual, so keep it out of local builds too.
        *(["textual", "rich"] if sys.platform == "win32" else []),
    ],
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="stemma",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon="assets/icons/stemma.ico" if sys.platform == "win32" else "assets/icons/icon_256.png",
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="stemma",
)
