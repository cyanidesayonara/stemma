"""Source and frozen-build diagnostics for release smoke checks."""

import os
import sys
import tempfile

from src.htdemucs_dml import is_dml_sidecar, prepare_dml_model_path
from src.version import __version__


def collect_model_providers() -> list[tuple[str, str]]:
    """Return ``(model file, provider actually selected)`` per cached model.

    ``get_available_providers()`` reports only what the *runtime* was built
    with. It cannot tell you whether a given model initialises on the GPU:
    HTDemucs models run via a cached ``.dml.onnx`` DirectML sidecar when
    DirectML is available, and ``create_onnx_session`` falls back to CPU if
    GPU initialisation fails while the runtime still advertises
    DmlExecutionProvider throughout.

    A release smoke check therefore has to build a session per model and
    ask which provider it landed on. That is the only claim worth making,
    and it is the one that regresses silently when an export changes.
    """
    # Deferred imports: this is an explicit smoke path and must not pull
    # ONNX Runtime into normal startup.
    from src.data_paths import platform_user_data_dir
    from src.onnx_session import (
        create_onnx_session,
        selected_session_provider,
    )

    models_dir = os.path.join(platform_user_data_dir(), "models")
    if not os.path.isdir(models_dir):
        return []

    results: list[tuple[str, str]] = []
    for name in sorted(os.listdir(models_dir)):
        if not name.endswith(".onnx") or is_dml_sidecar(name):
            continue
        session_path = prepare_dml_model_path(os.path.join(models_dir, name))
        try:
            session = create_onnx_session(session_path)
        except Exception as exc:  # noqa: BLE001 - reported, never raised
            results.append((name, f"unavailable ({type(exc).__name__})"))
            continue
        results.append((name, selected_session_provider(session)))
    return results


def collect_librosa_version() -> str:
    """Import the librosa modules stemma uses and return librosa's version.

    librosa loads its submodules lazily, so a frozen build that is missing
    one still starts and only fails on the first Speed, Pitch, or detection
    call. Importing them here lets the release smoke check catch that.
    """
    try:
        # Deferred imports: an explicit smoke path; normal startup must not
        # pay for librosa (numba) before the first render.
        import librosa
        import librosa.beat  # noqa: F401
        import librosa.effects  # noqa: F401
        import librosa.feature  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - reported, never raised
        return f"unavailable ({type(exc).__name__}: {exc})"
    return librosa.__version__


def collect_stretch_check() -> str:
    """Run live Speed and Pitch briefly and return soxr's version.

    The stretcher (``src.stretch``) needs soxr's compiled extension for any
    pitch change. Importing the package is not enough to prove a frozen
    build has it, so this stretches half a second of noise at 0.75x and
    +2 semitones through the real code path. Returns
    ``"unavailable (...)"`` when it fails or the output is silent.
    """
    try:
        # Deferred imports: an explicit smoke path; normal startup builds
        # the stretcher only when Speed or Pitch first moves.
        import numpy as np
        import soxr

        from src.stretch import StreamingStretcher

        rate = 44100
        noise = np.random.default_rng(0).standard_normal(
            (rate // 2, 2)).astype(np.float32) * 0.1
        position = [0]

        def source(count: int) -> tuple[np.ndarray, int]:
            start = position[0]
            chunk = noise[start:start + count]
            position[0] += len(chunk)
            return chunk, start

        stretcher = StreamingStretcher(rate, 2)
        stretcher.set_params(0.75, 2)
        out = stretcher.read(rate // 4, source)
    except Exception as exc:  # noqa: BLE001 - reported, never raised
        return f"unavailable ({type(exc).__name__}: {exc})"
    if not np.isfinite(out).all():
        return "unavailable (non-finite output)"
    if float(np.abs(out).max()) < 1e-4:
        return "unavailable (silent output)"
    return soxr.__version__


def collect_tui_check() -> str:
    """Draw a small screen with the terminal UI's toolkit, headless.

    The Linux build bundles the terminal UI (``--tui``); the Windows build,
    a windowed executable with no terminal, does not. Textual loads its
    widgets lazily, so importing the package alone would not prove a frozen
    build has them: this imports every widget the TUI uses and renders a
    waveform through Textual's headless driver. Returns
    ``"textual <version> (rendered)"``, ``"not bundled"``, or
    ``"unavailable (...)"``.
    """
    try:
        # Deferred import: textual is optional (source runs and the Linux
        # build only), and normal startup never loads it.
        import textual
    except ImportError:
        return "not bundled"
    try:
        # Deferred imports: an explicit smoke path, as above.
        import asyncio

        import numpy as np
        from textual.app import App
        from textual.widgets import Static

        import src.tui.app  # noqa: F401 - imports every widget the TUI uses
        from src.tui.render import waveform_rows

        class _Probe(App):
            def compose(self):
                rows = waveform_rows(np.array([0.2, 1.0, 0.5]), 3, 2)
                yield Static("\n".join(rows))

        async def render() -> str:
            app = _Probe()
            async with app.run_test(size=(20, 4)) as pilot:
                await pilot.pause()
                strips = app.screen._compositor.render_strips()
                return "".join(strip.text for strip in strips)

        text = asyncio.run(render())
        version = textual.__version__
    except Exception as exc:  # noqa: BLE001 - reported, never raised
        return f"unavailable ({type(exc).__name__}: {exc})"
    if "█" not in text:
        return "unavailable (nothing rendered)"
    return f"textual {version} (rendered)"


def collect_youtube_js_check() -> str:
    """Check yt-dlp-ejs solver scripts and a supported JS runtime."""
    try:
        # Deferred imports: an explicit smoke path; normal startup does not
        # pull yt-dlp or yt-dlp-ejs until a URL import starts.
        import yt_dlp
        import yt_dlp_ejs
        import yt_dlp_ejs.yt.solver

        from src.downloader import js_runtimes_option

        if not yt_dlp_ejs.yt.solver.core() or not yt_dlp_ejs.yt.solver.lib():
            return "unavailable (empty yt-dlp-ejs scripts)"
        ydl = yt_dlp.YoutubeDL({
            "js_runtimes": js_runtimes_option(),
            "quiet": True,
        })
        for runtime in (ydl._js_runtimes or {}).values():
            info = getattr(runtime, "info", None)
            if info is not None and info.supported:
                return f"{info.name} {info.version} (yt-dlp-ejs {yt_dlp_ejs.version})"
        return "unavailable (no supported JS runtime)"
    except Exception as exc:  # noqa: BLE001 - reported, never raised
        return f"unavailable ({type(exc).__name__}: {exc})"


def collect_diagnostics() -> dict[str, str | list[str]]:
    """Return app and ONNX Runtime version/provider diagnostics."""
    # Deferred import: diagnostics is an explicit smoke path, while normal
    # startup must not eagerly load the heavy ONNX Runtime package.
    import onnxruntime as ort

    return {
        "stemma_version": __version__,
        "onnxruntime_version": ort.__version__,
        "librosa_version": collect_librosa_version(),
        "soxr_version": collect_stretch_check(),
        "youtube_js_runtime": collect_youtube_js_check(),
        "terminal_ui": collect_tui_check(),
        "available_providers": list(ort.get_available_providers()),
        "model_providers": [
            f"{name}: {provider}"
            for name, provider in collect_model_providers()
        ],
    }


def format_diagnostics(
    diagnostics: dict[str, str | list[str]],
) -> str:
    """Format release diagnostics as stable, human-readable text."""
    providers = ", ".join(diagnostics["available_providers"])
    lines = [
        f"stemma version: {diagnostics['stemma_version']}",
        f"ONNX Runtime version: {diagnostics['onnxruntime_version']}",
        f"librosa version: {diagnostics.get('librosa_version', 'unknown')}",
    ]
    soxr_version = str(diagnostics.get("soxr_version", "unknown"))
    if soxr_version[:1].isdigit():
        lines.append(f"soxr version: {soxr_version} (live speed and pitch ran)")
    else:
        lines.append(f"soxr version: {soxr_version}")
    lines.append(
        f"YouTube JS runtime: {diagnostics.get('youtube_js_runtime', 'unknown')}"
    )
    if "terminal_ui" in diagnostics:
        lines.append(f"Terminal UI: {diagnostics['terminal_ui']}")
    lines.append(f"Available ONNX providers: {providers}")
    model_providers = diagnostics.get("model_providers") or []
    if model_providers:
        lines.append("Provider selected per cached model:")
        lines.extend(f"  {entry}" for entry in model_providers)
    else:
        lines.append("Provider selected per cached model: (no models cached)")
    return "\n".join(lines)


def diagnostics_requested(argv: list[str]) -> bool:
    """Return whether this process should run release diagnostics."""
    return any(
        arg == "--diagnostics"
        or arg == "--diagnostics-file"
        or arg.startswith("--diagnostics-file=")
        for arg in argv[1:]
    )


def _diagnostics_file_path(argv: list[str]) -> str | None:
    """Parse the optional diagnostics output path or raise ``ValueError``."""
    for index, arg in enumerate(argv[1:], start=1):
        if arg.startswith("--diagnostics-file="):
            path = arg.partition("=")[2]
            if not path:
                raise ValueError("--diagnostics-file requires a path")
            return path
        if arg == "--diagnostics-file":
            if index + 1 >= len(argv) or argv[index + 1].startswith("--"):
                raise ValueError("--diagnostics-file requires a path")
            return argv[index + 1]
    return None


def _write_diagnostics_file(path: str, content: str) -> None:
    """Atomically write UTF-8 diagnostics to *path*."""
    absolute = os.path.abspath(path)
    directory = os.path.dirname(absolute)
    os.makedirs(directory, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{os.path.basename(absolute)}.",
        suffix=".tmp",
        dir=directory,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as output:
            output.write(content)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, absolute)
    except Exception:
        try:
            os.remove(temporary)
        except OSError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    """Write requested diagnostics and return a process exit code."""
    argv = sys.argv if argv is None else argv
    try:
        output_path = _diagnostics_file_path(argv)
    except ValueError as exc:
        if sys.stderr is not None:
            print(str(exc), file=sys.stderr, flush=True)
        return 2

    console_requested = "--diagnostics" in argv[1:]
    if not console_requested and output_path is None:
        return 2

    content = format_diagnostics(collect_diagnostics())
    if output_path is not None:
        _write_diagnostics_file(output_path, content)
    if console_requested and sys.stdout is not None:
        print(content, file=sys.stdout, flush=True)
    return 0
