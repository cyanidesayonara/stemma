# stemma

A Windows and Linux desktop music player with AI stem separation.

Import a song, separate it into stems (vocals, drums, bass, guitar, piano, other), mute/solo any stem, adjust volumes, and play along with your instrument.

Latest stable release: **v3.7.0**.

## Download

Website, with a playable mixer demo: https://cyanidesayonara.github.io/stemma/

**Microsoft Store (recommended):** [stemma on the Microsoft Store](https://apps.microsoft.com/detail/9p2w12l8f381)

**Portable zip (Windows):** Download **stemma.zip** from the [latest GitHub Release](https://github.com/cyanidesayonara/stemma/releases/latest) (or [itch.io](https://cyanidesayonara.itch.io/stemma)), extract anywhere, and run `stemma.exe`. No installation required. ONNX models download automatically on first import.

**Linux AppImage:** Download **stemma-x86_64.AppImage** from the [latest GitHub Release](https://github.com/cyanidesayonara/stemma/releases/latest) (or [itch.io](https://cyanidesayonara.itch.io/stemma)), mark it executable (`chmod +x stemma-x86_64.AppImage`), and run it for the desktop app or with `--tui` for the terminal UI. It runs on Ubuntu 22.04, Debian 12, and newer.

> Windows SmartScreen may show a warning for unsigned executables. Click **More info** then **Run anyway**.

### Requirements

- Windows 10/11 or Linux (x86_64)

## Features

### The practice cockpit

- A tall stacked waveform with one colored lane per stem, sharing the
  playhead and A-B loop region; muted stems dim in place.
- Practice controls grouped into three cards: Loop and Trainer, Speed and
  Pitch, Metronome and Count-in.
- Key, chord, and tempo in one readout strip under the waveform.
- Play, stop, record, and master volume anchored at the bottom while the
  practice content scrolls.

### Separation

- HTDemucs v4 four-stem (vocals, drums, bass, other) and six-stem (adds
  guitar and piano) separation on the GPU via DirectML, with automatic
  CPU fallback and a clear report of which ran.
- MDX-Net two-stem separation (vocals + other) on the GPU via
  DirectML, with automatic CPU fallback and a clear report of which ran.
- SCNet Small, a fast four-stem model, and Mel-Band RoFormer, an optional
  larger two-stem model for the cleanest vocals, on DirectML as well.
- Imports run in the background, one after another, with progress in the
  library. Import from a file, by drag and drop, or from a YouTube URL;
  choose or drop several files to import them all at once.
- Play a song while it is still separating: the empty player opens it as
  soon as its first part is ready, and the song being separated can be
  opened from the library at any time, even while another song plays.
  The waveform shows how far separation has got.
- Post-processing (Wiener filtering and soft gating) to reduce bleed
  between stems.
- ONNX Runtime inference, no PyTorch. Models download on first use and are
  checksum-verified.

### Practice

- Per-stem mute, solo, and volume, plus pan and a three-band EQ (low,
  mid, high) from each stem's Pan/EQ button, remembered per song.
- A-B loop, pitch-preserving speed presets, and pitch transposition
  (plus or minus 7 semitones), applied live while the song plays. The key
  and chord readouts follow the transposition.
- Loop Trainer: with a loop set, speed steps up one preset on each repeat,
  from a chosen start speed up to 1.0x.
- Saved loops: keep up to 20 named loops per song (the bookmark button in
  the Loop card, or Shift+S), and go back to one from the same menu or
  step through them with Shift+N and Shift+P.
- Automatic tempo, key, beat, and live chord detection.
- A chord lane under the stem waveforms: the whole song's chords on the
  waveform's timeline, plus the next few bars large enough to read ahead
  while playing. Click a chord to jump to it; View > Chord Lane hides it.
- Song sections (experimental): a ruler above the stem waveforms splits
  the song into sections on its bar lines, with the same letter for
  sections that sound alike. Click a section to jump to it; double-click
  it, or press Shift+L, to loop it bar-accurately. Right-click a section
  to rename, split, or merge it, and drag the line between two sections to
  move it; edits are kept per song and can be reset to what was detected.
  View > Song Sections hides it.
- Metronome with tap tempo, beat sync to the track, and a nudge offset;
  optional count-in before playback and before each loop repeat.
- Hide what you don't use: the View menu shows or hides the Key, Chord and
  Tempo strip and each practice card, or right-click a card's title to hide
  it. View > Show All brings everything back. A hidden card's loop or
  metronome keeps running, and its keyboard shortcuts still work.

### Playing along

- Record takes over the stems through your audio interface, at 1.0x speed
  and the original pitch. Takes appear as mixer rows and can be nudged to
  line up.
- Export the mix as you hear it (mute, solo, volumes, pan, and EQ), a single stem,
  or just the loop region, as WAV or MP3, optionally with the count-in
  prepended.

### Library, setlists, and queue

- Library with search, metadata editing, repeat, shuffle, and autoplay.
- Tags (search finds them too) and a practice status per song: learning,
  practicing, or ready.
- Ordered setlists for a lesson or a gig: drag to reorder, and Play
  Setlist plays them through. Browsing another setlist or tag does not
  change what plays next.
- A play queue apart from the library: Play Next and Add to Queue from a
  song's menu, reorderable, with Q to show it.
- Each song keeps its own loop, speed, and pitch, shown on its row with
  its status. Autoplay (library, setlist, or queue) moves on past a song
  with a saved loop.
- Select several songs with Ctrl+click or Shift+click (in the song list,
  also Ctrl+A for all, Ctrl+Space for the current song, and Esc to clear)
  to queue, tag, add to a setlist, export, or remove them together. Export writes one mix per song or separate stem files.

### Everything else

- Session restore: last song, position, mixer, loop, speed, metronome,
  count-in, and takes.
- Keyboard shortcuts for nearly everything (below).
- Dark and light themes; choose the data folder and audio devices under
  **Edit > Preferences**.
- 100% local processing. No cloud, no account, no subscription.

## Development

Setup, validation, packaging, and the contribution workflow are in
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md). The short version, in
PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python main.py
```

Without a window: `python main.py separate song.mp3 --model scnet_small`
adds a file to the library and separates it, and `python main.py --tui`
opens the terminal UI (it needs `textual`, which `requirements-dev.txt`
installs; the Linux AppImage includes it: `./stemma-x86_64.AppImage --tui`).
See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#terminal-ui-and-command-line).

Run the fast test suite:

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
python -m pytest -m "not slow and not hardware"
```

## Keyboard Shortcuts

| Key | Action |
|-----|--------|
| Space | Play / Pause (presses the focused button, if one has focus) |
| Enter | Press the focused button |
| Tab | Move keyboard focus between controls |
| S | Stop |
| Left / Right | Seek -/+ 5 seconds |
| Home / End | Jump to start / end |
| 0-9 | Jump to 0%–90% position |
| Up / Down | Master volume |
| Shift+Up / Down | Speed up / down |
| Shift+Left / Right | Transpose -/+ 1 semitone |
| Ctrl+1-6 | Mute/unmute vocals, drums, bass, other, guitar, piano |
| A / B | Set loop point A / B |
| L | Toggle A-B loop |
| Shift+L | Loop the song section playing (experimental) |
| Shift+S | Save the loop |
| Shift+N / Shift+P | Next / previous saved loop |
| Ctrl+O | Import a song |
| Ctrl+, | Preferences |
| Ctrl+Q | Quit |
| M | Toggle metronome |
| C | Toggle count-in |
| R | Arm / disarm recording |
| N / P | Next / previous song |
| Q | Toggle play queue |
| Ctrl+Click, Shift+Click | Select several songs |
| Ctrl+A / Esc | Select all / none (song list) |
| Ctrl+Space | Select / deselect song (song list) |
| F1 | Keyboard shortcuts dialog |

Use **Help > Keyboard Shortcuts** in the app for the authoritative list (same bindings as above).

## Project Documentation

- [PROJECT.md](PROJECT.md): architecture and technical reference
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): setup, testing, diagnostics,
  packaging, and contribution workflow
- [docs/ROADMAP.md](docs/ROADMAP.md): short roadmap backed by GitHub issues
- [CHANGELOG.md](CHANGELOG.md): shipped release notes
- [AGENTS.md](AGENTS.md): guidance for coding agents
- [docs/store-release-pipeline.md](docs/store-release-pipeline.md): release
  and Microsoft Store operations
- [docs/privacy-policy.md](docs/privacy-policy.md): Store privacy policy
- [docs/website.md](docs/website.md): the GitHub Pages site and its deploy

## Support

stemma is free. If it helps your practice, you can
[leave a tip on Ko-fi](https://ko-fi.com/santtunykanen).

## License

MIT

## Credits

- **HTDemucs v4** — Meta AI Research (MIT); ONNX export from
  [rysertio/Demucs-onnx](https://huggingface.co/rysertio/Demucs-onnx)
- **MDX-Net models** — trained by the [Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui) project and its developers (MIT); thank you to UVR for making them available
- **beat_this** — beat/downbeat tracking model by the Institute of
  Computational Perception, JKU Linz (ISMIR 2024, MIT); ONNX export from
  [mosynthkey/beat_this_cpp](https://github.com/mosynthkey/beat_this_cpp)
