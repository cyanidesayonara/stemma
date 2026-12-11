"""Which way stemma was started, from the command line alone.

``main.py`` reads these before the splash screen, so this module imports
nothing: the command-line modes (``src/cli.py``) pull in QtCore and the
CLI helpers, and only a process that asked for them should pay for it.
"""

# The GUI's single-instance lock. Every process that writes the library
# (the GUI, ``separate``, ``--tui``) holds it.
SINGLE_INSTANCE_KEY = "stemma_single_instance_v1"

# Set to "1" to skip the modal startup notices (no audio output, data folder
# reset, library recovered) when no one is there to dismiss them. The test
# suite sets it; GitHub Actions is detected through CI=true instead.
NO_STARTUP_DIALOGS_ENV = "STEMMA_NO_STARTUP_DIALOGS"

PORTAUDIO_MISSING = (
    "PortAudio is not installed, so stemma cannot play audio.\n"
    "On Debian/Ubuntu, install it with:\n"
    "    sudo apt install libportaudio2"
)


def is_portaudio_missing(exc: BaseException) -> bool:
    """True when *exc* is sounddevice failing to find the PortAudio library."""
    return isinstance(exc, OSError) and "portaudio" in str(exc).lower()


def separate_requested(argv: list[str]) -> bool:
    """True when *argv* asks for the headless ``separate`` command."""
    return len(argv) > 1 and argv[1] == "separate"


def tui_requested(argv: list[str]) -> bool:
    """True when *argv* asks for the terminal UI."""
    return "--tui" in argv[1:]
