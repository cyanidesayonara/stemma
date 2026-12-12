# stemma

A Windows and Linux desktop music player with AI stem separation. Import a song, separate it into stems, mute/solo individual instruments, play along.

**Local-only. No cloud, no subscriptions, no command line needed.** Distributed through the Microsoft Store, GitHub Releases, and itch.io.

Latest stable release: **v3.7.0**. Release notes live in `CHANGELOG.md`;
future scope lives in `docs/ROADMAP.md`.

---

## Concept

1. Import a song (MP3/WAV/FLAC, or a YouTube URL)
2. AI separates it into stems (vocals, drums, bass, guitar, piano, other)
3. Mute/solo any stem, loop, slow down, or transpose, and play along
4. Record takes over the stems; export stems, mixes, or loop regions

---

## Decisions

| Decision | Choice | Notes |
|---|---|---|
| **Name** | stemma (always lowercase) | |
| **Platform** | Windows and Linux desktop | Windows GUI; Linux AppImage (GUI + `--tui` terminal UI) |
| **Acceleration** | DirectML when supported | Every model selects DirectML on Windows (HTDemucs and SCNet via a cached `.dml.onnx` sidecar) or reports CPU fallback |
| **Inference runtime** | `onnxruntime-windowsml` on Windows, mainline `onnxruntime` on Linux | `onnxruntime-directml` stopped releasing at 1.24.4 (March 2026) and Microsoft keeps DirectML in sustained engineering. `onnxruntime-windowsml` is the maintained build of the same runtime: it bundles the same `DirectML.dll` and `DmlExecutionProvider`, needs no Windows App SDK for the DirectML and CPU providers, and keeps the `.dml.onnx` patcher necessary. Windows ML vendor execution providers (Windows 11 24H2+) are not used. |
| **Stems** | 2-stem, 4-stem, and 6-stem models | Selected per import: standard and fast 4-stem, 6-stem, fast and high-quality 2-stem |
| **Distribution** | Microsoft Store (primary); portable `stemma.zip` and Linux `stemma-x86_64.AppImage` on GitHub Releases and itch.io | Models download on first run |
| **Python** | 3.14 local, 3.12 CI/release | See `docs/DEVELOPMENT.md` |

---

## Tech Stack

| Component | Choice | Why |
|---|---|---|
| **Language** | Python 3.12 for CI and releases (3.14 works for local development) | Rich audio ecosystem |
| **GUI** | PySide6 (Qt 6) | Modern look, powerful widgets, LGPL |
| **Inference** | ONNX Runtime (`onnxruntime-windowsml` on Windows, `onnxruntime` on Linux) | No PyTorch; shared DirectML-first session setup with CPU fallback |
| **Stem Models** | HTDemucs v4, MDX-Net, SCNet Small, and Mel-Band RoFormer ONNX | Downloaded and checksum-verified on first use |
| **Audio Playback** | `sounddevice` + `soundfile` | Callback-based multi-track mixing via NumPy |
| **Audio Processing** | `numpy` | Efficient buffer manipulation |
| **Export** | `soundfile` (WAV), `lameenc` (MP3) | Individual stems or custom mix |
| **YouTube Import** | `yt-dlp` + `ffmpeg` | Download audio from YouTube URLs |
| **Packaging** | PyInstaller | One-folder (COLLECT) build shipped as `stemma.zip`; `stemma.msix` is the Store upload, kept as a Release workflow artifact |
| **Time/pitch processing** | `src/stretch.py` (numpy phase vocoder + `soxr`) | Real-time on the mix, like DAWs and practice apps: changes apply within a frame, nothing is pre-rendered; librosa's vocoder plus identity phase locking, so the mix keeps its level (#227); speed and pitch in one pass |

### Why HTDemucs v4?

- **Developer**: Meta AI Research — MIT license (fully open, free)
- **4-stem**: Vocals, Drums, Bass, Other
- **6-stem variant**: Adds Guitar + Piano (exactly what we need)
- **DirectML support**: `src/htdemucs_dml.py` rewrites incompatible ops into a
  cached `.dml.onnx` sidecar so four/six-stem separation runs on DirectML
  with automatic CPU fallback
  ([issue #125](https://github.com/cyanidesayonara/stemma/issues/125))

### Why ONNX Runtime over PyTorch?

- ONNX Runtime avoids shipping the PyTorch training/runtime stack
- DirectML gives every model a Windows GPU path without a CUDA
  toolkit and preserves a CPU fallback on unsupported systems
- Proven approach: Intel's OpenVINO Audacity plugin and others use the same pattern
- Models are converted once from PyTorch → ONNX format and hosted on HuggingFace

---

## Project Structure

```
stemma/
├── main.py                 # diagnostics, CLI, or TUI dispatch, or Qt startup
├── src/
│   ├── separator.py        # HTDemucs four/six-stem engine
│   ├── stft_utils.py       # vectorized scipy.fft STFT/iSTFT helpers
│   ├── htdemucs_dml.py     # DirectML graph patcher and sidecar cache
│   ├── mdx_separator.py    # MDX two-stem engine
│   ├── scnet_separator.py  # SCNet Small fast four-stem engine
│   ├── roformer_separator.py # Mel-Band RoFormer high-quality two-stem engine
│   ├── onnx_session.py     # shared DirectML-first session policy
│   ├── separation_queue.py # serialized background jobs
│   ├── player.py           # multi-track audio engine
│   ├── stretch.py          # real-time speed and pitch (phase vocoder)
│   ├── stem_tone.py        # per-stem pan and three-band EQ
│   ├── library.py          # persistent song index and recovery
│   ├── play_queue.py       # play queue and setlist playback order
│   ├── practice_state.py   # loop, speed, and pitch per song
│   ├── exporter.py         # stem and mix export
│   ├── batch_export.py     # export of several songs
│   ├── beat_detector.py    # beat, tempo, key, and chord analysis
│   ├── song_sections.py    # experimental song-section detection
│   ├── cli.py              # headless `separate` command and `--tui` entry
│   ├── song_files.py       # a song's stem and take files, Qt-free
│   ├── tui/                # Textual terminal UI over the same backend
│   └── ui/                 # Qt presentation and interaction
├── tests/                  # fast, slow-model, and hardware-marked tests
├── scripts/                # assets, screenshots, version sync, model cache,
│                           # MSIX build, Store listing and Partner Center
├── store/                  # Store listing source of truth (listing.yaml)
├── assets/                 # icons, brand art, startup audio, Store screenshots
├── docs/                   # development, roadmap, Store, policy, history
├── stemma.spec             # PyInstaller one-folder build
└── msix/AppxManifest.xml   # Desktop Bridge package identity
```

---

## Module Specifications

### `separator.py` — Stem Separation Engine
- Loads HTDemucs ONNX through the shared session factory, using
  `src/htdemucs_dml.py` to generate and cache a DirectML-compatible
  `.dml.onnx` sidecar when GPU execution is available
- Falls back to CPU on DirectML or sidecar initialization failure and reports
  the selected provider in progress
- Handles resampling (`soxr`) and batched STFT/iSTFT (`stft_utils.py` +
  `scipy.fft`) outside the ONNX model, overlapping CPU post-processing with
  DirectML inference
- Runs in background `QThread`, emits progress signals
- Supports both `htdemucs` (4-stem) and `htdemucs_6s` (6-stem)

### `mdx_separator.py` — Two-Stem Separation Engine
- Produces vocals and backing (`other`) stems
- Requests DirectML through the shared session factory, falls back to CPU
  on session-init failure, and reports the selected provider in progress
- Handles resampling (`soxr`) and STFT/iSTFT packing, windowing, context trim,
  and reconstruction via `stft_utils.py` without PyTorch

### `scnet_separator.py` and `roformer_separator.py` — Model Tiers
- SCNet Small: a fast four-stem tier (drums, bass, other, vocals), patched
  for DirectML like HTDemucs. Its STFT matches SCNet's
  `torch.stft(center=True, normalized=True)` without a window: rectangular,
  reflect-padded, scaled by 1/sqrt(n_fft) (#294)
- Mel-Band RoFormer: an opt-in, larger high-quality two-stem tier; `other`
  is the mix minus the vocals
- Both resample to 44.1 kHz for inference, overlap-add fixed-length chunks,
  and save at the source sample rate

### Progressive playback (#13)
- Every engine emits `progressive_ready(stems, frames, rate)` once and
  `progressive_chunk(start, end, stems)` for each range no later chunk can
  change; `SeparationQueue` forwards them with the song id
- `MainWindow` writes every chunk of the running job into a
  `SeparationBuffer` (`src/progressive_buffer.py`) from its first chunk,
  open or not (#300). Opening the song (the empty player does it by itself
  on the first chunk, once; otherwise from its library row, the only
  separating row that can be selected) hands the buffer's arrays to the
  player without a copy (`adopt_progressive_stems`); later chunks only move
  its edge on (`extend_progressive`). Closing it or opening another song
  leaves the buffer filling, so it can be reopened; the buffer is freed
  when the job finishes or fails, and `finish_progressive_stems` unlocks a
  song that is open. Playback, seeks, and loop points are clamped to the
  separated part, and the audio callback outputs silence at that edge
  until the next chunk
- HTDemucs resends its Wiener-filtered stems over the whole song before
  saving; large chunks are applied in 10 s slices across event-loop turns
- The waveform veils the part not separated yet; recording, export, chords,
  and sections wait until separation finishes

### `onnx_session.py` — Execution-Provider Policy
- Keeps the heavy ONNX Runtime import deferred until inference/diagnostics
- Configures DirectML for sequential execution with memory patterns disabled
- Retries with CPU when DirectML session creation fails
- Callers may pass `use_gpu=False` to force CPU execution (used as fallback
  when a DirectML sidecar fails to load)
- Supplies a stable user-facing provider label

### `beat_detector.py` — Musical Analysis
- BPM detection and beat/downbeat tracking via the `beat_this` ONNX model (chunked inference)
- Key detection using Krumhansl-Schmuckler profiles
- Chord detection (major/minor) with Viterbi smoothing
- On whole-song detection only, experimental song sections
  (`song_sections.py`) from the same chroma the chords use
- `transpose_key()` helper for shifting a detected key by semitones (used by pitch shift)
- `DETECTION_VERSION` gates saved beats, chords, and sections: a song saved
  by an older detector is analysed again when opened

### `song_sections.py` — Experimental Song Sections
- numpy and librosa only. Per-bar chroma (shared with chord detection),
  MFCC timbre, and loudness are averaged over four bars around each bar
  (so a section cycling through its progression reads as one steady
  thing) and scaled by single-bar spread; Foote checkerboard novelty on
  the bars' Gaussian self-similarity matrix proposes changes; each must
  also move the bars on its two sides apart far more than chance, judged
  against how closely bars match the bars they repeat, so random
  bar-to-bar variation (white noise) gives no sections. Changes are kept
  at least four bars apart and above an absolute floor, so a song that
  never changes gets no sections rather than arbitrary ones
- Boundaries are detected downbeats (every fourth beat when there are
  none), so a section loop starts and ends on bar lines
- Labels are letters (A, B, A, B, C); sections whose mean features are
  alike share one. Verse or chorus names are not guessed
- Sections are `(start_s, end_s, label)`, kept on the player and saved
  with the song's detection (`detection/<id>/sections`)

### `model_manager.py` — Model Download & Cache
- Checks if ONNX model files exist under the app data directory (`models/`)
- `ModelDownloader` (`QThread`): downloads immutable model artifacts on first run
- Verifies reviewed SHA-256 values before atomically publishing cached files
- Signals: `progress`, **`download_complete(str)`** (model path; not named `finished`, to avoid shadowing `QThread.finished`), `error`
- Manages HTDemucs, MDX, SCNet, RoFormer, and beat_this model files

### `import_messages.py` — Import Error Text
- `format_import_error(message)` maps raw exceptions to short, readable strings (disk full, permission, network, SSL, HTTP/404, timeout, cancel, truncation)

### `player.py` — Multi-Track Audio Player
- Keeps a synchronous stem-loading API while exposing separate read/apply
  steps for background UI loading
- `sounddevice.OutputStream` callback: reads buffers per stem, applies gain, sums to output; optional metronome click mix; optional count-in pre-roll before advancing `_current_frame`
- API: `play()`, `pause()`, `stop()`, `seek()`, `set_mute()`, `set_solo()`, `set_volume()`
- Per-stem volume control (0.0-2.0)
- Speed and pitch are applied live in the callback: `StreamingStretcher` paths (src/stretch.py) stretch the mix as it plays, primed off the audio thread when built or seeked. Positions, loop points, beats, and chords stay in song frames at any speed; clicks are mixed after stretching. Recording takes get their own unpitched path unless they follow the pitch
- A-B loop: `set_loop_a()`, `set_loop_b()`, `set_looping()`, `clear_loop()`. While looping is on and the region is valid (`B > A`), **Stop** seeks to loop A (not track start); **seek** clamps into `[A, B)` (outside snaps to A)
- Metronome and count-in settings (BPM, volume, beats, loop-repeat count-in)
- Recording: full-duplex `sd.Stream` captures input at the playback frame position; position-indexed buffer auto-handles loop wraps; saves as `recording_takeN.wav` with optional latency offset via `np.roll`; `recording_saved` signal; a take that is digital silence (peak below -80 dBFS, as when Windows denies microphone access) is kept and followed by `recording_silent`, which the window shows as a warning pointing to the microphone privacy settings
- Tracks playback position for UI sync
- PortAudioError on open/start and mid-playback stream loss (`finished_callback` or inactive stream): stream cleanup, pause, and **`playback_failed`** signal (user-facing message for UI dialogs)

### `library.py` — Song Library
- Versioned JSON index (schema 2): songs `{id, title, artist,
  original_path, stems_path, model_used, date_added, tags,
  practice_status}` and ordered setlists `{id, name, song_ids}`. A v1 list
  is migrated on load
- Restricts destructive operations to this library's `songs/` root and
  rejects unsafe persisted paths
- Rolls back memory and disk state when persistence fails
- Uses atomic writes, preserves a corrupt index, and rebuilds from safe
  on-disk song directories
- Treats a model-specific atomic completion marker plus the expected stem
  set as authoritative for new separation jobs; legacy complete songs remain
  compatible

### `play_queue.py` — Play Queue
- Up Next queue, active setlist, shuffle, and history, kept apart from the
  library view: browsing a setlist or tag does not change what plays next

### `practice_state.py` — Per-Song Practice State
- Loop region, speed, and pitch per song, stored in settings
  (`practice/<id>`) rather than the library index, because they change on
  every adjustment
- A song loaded by autoplay gets its loop points back without looping, so
  a setlist can move on
- Saved loops (#299): up to 20 named `SavedLoop(name, a, b)` per song, in
  the same JSON. A new loop is named after the section it matches, else
  its times; names are unique per song. Old stored states load with none.
  `PlayerControls` holds the open song's list and builds the bookmark
  menu each time it opens; `MainWindow` loads it before either restore
  path, since both end in a store that would otherwise write it away
- Section edits (#309) and each stem's pan and EQ (#310) are kept in the
  same JSON (`sections`, `stem_pans`, `stem_eqs`); neutral values are not
  stored, and unusable ones load as neutral

### `stem_tone.py` — Per-Stem Pan and EQ (#310)
- Pan is a stereo balance (centre leaves both channels alone, so it costs
  nothing); the EQ is three RBJ biquads (250 Hz low shelf, 1 kHz peak,
  4 kHz high shelf, each -12 to +12 dB) run as one `sosfilt` cascade
- `EqFilter` carries its state from block to block, so the live EQ adds no
  latency or seams, and glides each band 0.5 dB per 64 frames toward a new
  setting, so even Reset from +12 dB does not click. Each read path (the
  direct mix, each stretcher's source reader) owns its filters, since the
  state is the audio that path read. A settled flat filter passes audio
  through, and a pan change ramps over 5 ms like a volume change
- `MultiTrackPlayer._mix_stems_into` applies both on the direct and the
  stretched paths; `shape_stem` applies the same filter to a whole stem for
  Export Mix, before a loop region is cut, so the region starts with the
  filter running

### `exporter.py` — Stem Export
- Export individual stems or custom mix (the mix you hear: current mute/solo, stem volumes, pan, EQ, and take nudge, at the original speed and pitch; the master volume is the listening level and is not applied) as WAV or MP3
- MP3 encoding via `lameenc` (320kbps CBR, no ffmpeg needed)
- Peak normalization instead of hard clipping
- Background export via `ExportWorker` QThread
- `batch_export.py` exports several songs to a folder, one mix per song or
  separate stem files, without overwriting existing files

### `post_processing.py` — Audio Post-Processing
- Wiener filtering: magnitude-based soft masks reduce inter-stem bleed
- Soft gating: RMS-envelope-driven gate suppresses faint ghost artifacts
- Chunked processing (~10s windows) to bound memory usage

### `waveform.py` — Waveform Peak Computation
- Pure numpy, no Qt dependency
- `compute_peaks()`: sums active stems weighted by volume, computes per-bin peak amplitude
- Respects mute/solo state (same logic as audio callback)

### UI Modules
- **`main_window.py`** — Coordinates the library, player, separation queue,
  session restore, navigation, and generation-safe asynchronous stem reads.
  Only the current `(song, generation)` may update player/UI state or surface
  an error.
- **`player_controls.py`** — Composition facade and coordinator over the
  practice cockpit components. It owns the layout: a scrolling column of
  waveform, song readout, practice cards, and stem mixer, with the transport
  anchored below it. Waveform-peak and detection work use generations so
  stale futures cannot overwrite current state.
  - **`waveform_panel.py`** / **`waveform_stack_widget.py`** — Stacked
    per-stem waveform lanes in stem colors with a shared playhead, A-B loop
    shading, click/drag-to-seek, and mute/solo shown as lane dimming. The
    stack prefers 280px, yields to a 120px floor in short windows, and in
    tall windows grows into spare height up to about 110px per lane (520px
    at most, never capped below 280px).
  - **`chord_lane.py`** — Fixed-height lane under the stem lanes in the
    same card: an overview row of the whole song's chords on the stem
    lanes' time axis, and a read-ahead row showing the current bar and the
    next seven, scrolling with the playhead. Labels follow transposition.
    The player's `chord_sequence` is the one source of truth for the lane,
    the chord badge, and the saved session, and always covers the whole
    song: a loop re-detection analyses only the loop, so `PlayerControls`
    splices its chords into the song's (`splice_chords`) instead of
    replacing them. The overview layer is cached; frames come from the
    20 Hz position updates.
  - **`section_ruler.py`** — Experimental, fixed-height ruler above the
    stem lanes in the same card, on their time axis: one block per song
    section, the current one in the accent, a section the A-B loop covers
    exactly outlined in the loop colour. Click seeks to a section's start;
    double-click (or Shift+L for the section playing) calls
    `PlayerControls.loop_section`, which sets A and B on the section's bar
    lines, turns looping on, and jumps in only from outside the section.
    Loop re-detections leave the sections alone. The blocks are cached;
    a frame repaints only when the current section or playhead pixel
    changes. View > Song Sections (Experimental) hides it.
    Sections are editable (#309): dragging the line between two sections
    moves it to the nearest bar line, and the right-click menu renames,
    splits, merges, or resets them. The ruler only emits requests;
    `PlayerControls` applies the pure edits in `song_sections.py` and
    stores the result in the song's `PracticeState.sections` (None shows
    the detected sections). The player's `sections` stay the detected
    ones, which is what the detection cache saves; section loops and loop
    names use the edited ones.
  - **`song_info_bar.py`** — Key, live chord, and tempo readout strip.
  - **`practice_rack.py`** — Loop and Trainer, Speed and Pitch, and
    Metronome and Count-in cards, which wrap to two rows in narrow windows.
    The strip and each card can be hidden from View (stored as
    `view/panel_<key>`) or from a right-click on its title; the cards still
    shown reflow as one row or wrap (two shown cards stack, so a narrow
    window never clips them). When the cards wrap for want of a few pixels,
    `MainWindow._make_room_for_cards` lends them up to 40 px of library
    width and takes it back once they fit without it, or would wrap anyway;
    a divider the user has dragged is left alone. Wrapped cards cost about
    100 px of height, which made a 1366 x 768 window scroll.
  - **`stem_mixer.py`** — Stem and recording-take rows (mute, solo, volume,
    take nudge and delete), each with a Pan/EQ button that opens
    `stem_tone_popup.py` and is lit while pan or EQ is in use.
  - **`transport_bar.py`** — Play, stop, record, time, and master volume.
- **`library_panel.py`** — Song list with search (titles, artists, and
  tags), a setlist and tag filter, setlist management and drag-reorder,
  practice badges, and metadata edit (double-click / context menu).
  Selecting a row loads the song, so presses that may become a drag, right
  clicks, and Ctrl/Shift clicks never change the current row: marks for
  batch actions are a separate set, dropped when a song leaves the view.
  Removal (single or batch) asks once.
- **`play_queue_widget.py`** — The Play Queue view in the sidebar: Up Next
  and the active setlist's remaining songs.
- **`batch_export_dialog.py`** — Stems, mix or separate files, and format
  for exporting several songs.
- **`import_dialog.py`** — File browser or YouTube URL, metadata fields, and
  2/4/6-stem model selection. Several files share an artist and model,
  with checks and questions asked once and the model downloaded before
  the library changes. Missing models download with progress; failures
  roll back the library row. Demucs imports perform preflight memory
  confirmation before persistence. Workers cancel and drain on rejection.
- **`preferences_dialog.py`** — Data directory, output/input devices,
  manual recording timing offset, default import model, export format, and
  MP3 bitrate

### `downloader.py` — YouTube Audio Download
- URL validation for youtube.com, youtu.be, music.youtube.com
- Metadata extraction (title, artist) via yt-dlp without downloading
- Audio download as MP3 (bestaudio + FFmpegExtractAudio, 320kbps)
- Prefers bundled ffmpeg via imageio-ffmpeg when available; falls back to ffmpeg on PATH
- Uses bundled QuickJS-ng (`qjs.exe`) and `yt-dlp-ejs` when present (falling back to supported runtimes on PATH), and forwards `yt-dlp` warnings and errors to the `stemma` logger
- Progress callback support for UI integration
- **`styles.py`** — Shared dark/light theme tokens and stylesheets

---

## Cross-Cutting Design Constraints

### Threading and lifecycle

- The PortAudio callback must not perform disk I/O, allocate large buffers,
  or invoke Qt.
- QThreads and futures are disconnected, cancelled where supported, retained
  while running, and drained before Qt teardown.
- Song loading, detection, and waveform peaks use monotonic generations.
  Results are applied only when their generation and song identity still
  match current state.
- Separation jobs run serially so concurrent imports do not multiply model
  memory usage.

### Persistence and recovery

- User data and model caches live in a writable per-user directory.
- JSON and completion-marker writes use temporary files plus atomic replace.
- Corrupt metadata is preserved for diagnosis; recovery only trusts paths
  below the library root.
- QSettings stores preferences and per-song session state. Loading applies
  that state only after the matching asynchronous stem load completes.

### Release integrity

- Source and manifest versions describe the current branch build. Tag builds
  still run `scripts/sync_release_version.ps1` before packaging.
- Runtime/build dependencies are locked with hashes for Python 3.12, in
  `requirements-release.txt` (Windows) and `requirements-release-linux.txt`
  (Linux AppImage). Packages the two share are on the same version; ONNX
  Runtime differs by design (`onnxruntime-windowsml` on Windows, mainline
  `onnxruntime` on Linux).
- Model downloads are pinned and checksum-verified, and so are the release
  tools fetched at build time (QuickJS-ng, `appimagetool` and its runtime,
  `butler`). Every GitHub Action is pinned to a commit SHA.
- Both release builds run Ruff, fast tests, PyInstaller, and frozen
  diagnostics before packaging (MSIX and ZIP; AppImage), then generate
  checksums. The AppImage is built on `ubuntu-22.04` and checked to need no
  glibc newer than 2.35.
- A GitHub Release is the authority for what shipped; code present on `main`
  is not by itself a release claim.

Development and release commands are in `docs/DEVELOPMENT.md` and
`docs/store-release-pipeline.md`.

---

## Reference Projects

| Project | Relevance |
|---|---|
| **OpenVINO Audacity Plugin** | Proves HTDemucs ONNX works; source code reference |
| **MISST** | Desktop stem separation + player GUI — closest to our vision |
| **Ultimate Vocal Remover (UVR5)** | Full-featured separator — complex but good reference |
| **Demucs Web** | Runs Demucs in browser via ONNX Runtime Web + WebGPU |
| **audio-separator** | Python CLI/library for stem separation |
| **deanturpin/stems** | C++ HTDemucs via ONNX Runtime — high-performance reference |

---

## Current Limitations

- Separation time depends on track length, model, hardware, drivers, and
  execution provider; no fixed timing is promised.
- Every separation model runs on DirectML GPU when supported, falling back
  to CPU otherwise.
- Stem isolation is model-dependent and can contain bleed or artifacts; the
  post-processing stage reduces some artifacts but does not guarantee a
  quality level.
- Recording alignment depends on the user's audio hardware and configured
  manual offset; the application does not promise automatic latency
  calibration.
