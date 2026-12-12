# Changelog

Shipped releases are listed in reverse chronological order. The detail
behind each change lives in its pull request; implementation notes up to
August 2026 are archived in
[`docs/DEVELOPMENT_LOG.md`](docs/DEVELOPMENT_LOG.md).

Release publication on GitHub is authoritative. Source code present on
`main` or a feature branch is not considered shipped until a release is
published.

## [v3.7.0](https://github.com/cyanidesayonara/stemma/releases/tag/v3.7.0) - 2026-12-12

A consolidation release: fixes and release hardening, no new features.

- The player fits the smallest window at 150% Windows text size. The
  practice cards stack one per row when two do not fit, the metronome volume
  moves to the Count-in row, and stem rows no longer reserve room for take
  controls when there are no takes (#326, #341).
- ONNX Runtime moves to `onnxruntime-windowsml` 1.30.1 on Windows, which
  keeps DirectML GPU separation (`onnxruntime-directml` stopped releasing at
  1.24.4), and to `onnxruntime` 1.32.0 on Linux (#336).
- The Linux AppImage builds on Ubuntu 22.04 from a hash-locked dependency
  set, runs the tests first, and fails the build if any bundled file needs a
  glibc newer than 2.35, so it runs on Ubuntu 22.04, Debian 12, and newer.
  The AppImage tools and the itch.io uploader are pinned by checksum (#335).
- AppStream metadata and an app-ID desktop entry ship in the AppImage, for
  Flathub and other Linux software centers (#338).
- The unsigned MSIX is no longer a GitHub Release download (Windows would
  not install it). Install from the Microsoft Store, or use the portable
  zip. Code signing for `stemma.exe` through SignPath is wired up but not yet
  active, so SmartScreen can still warn (#338, #339).

## [v3.6.0](https://github.com/cyanidesayonara/stemma/releases/tag/v3.6.0) - 2026-12-07

- Per-stem pan and three-band EQ (#310, #319). Each stem and recording-take
  row has a Pan/EQ popup with stereo balance and low (250 Hz), mid (1 kHz),
  and high (4 kHz) bands (+/-12 dB), applied live with smooth click-free
  glides on both direct and stretched playback paths, saved per song, and
  included in Export Mix.
- Editable song sections (#309, #318). Right-click any section in the ruler
  to rename, split, merge with a neighbour, or reset to detected sections,
  and drag a boundary line to move it to the nearest bar line. Edits are
  remembered per song and used when naming saved loops.
- Hide or show player panels (#320, #321). Toggle the Key, Chord and Tempo
  strip and each practice card from the View menu or by right-clicking its
  title, with View > Show All to restore them. Hidden cards keep running
  and keep their shortcuts. At 1366x768, the library lends up to 40 px so
  all three practice cards fit on one row without extra scrolling.
- Linux desktop support and AppImage release build (#308, #313), plus
  itch.io publishing for Windows and Linux (#307, #312, #314).
- Terminal UI (`--tui`, Textual, bundled in the Linux AppImage) and headless
  `separate` CLI command over the same backend (#315, #316, #317, #323,
  #324).
- Refreshed `yt-dlp` (`2026.12.6`) and `yt-dlp-ejs` (`0.9.0`) release lock
  (#329), and audit fixes for the separating section ruler placeholder and
  EQ filter cleanup (#325, #327).

## [v3.5.0](https://github.com/cyanidesayonara/stemma/releases/tag/v3.5.0) - 2026-12-04

- Named loops per song (#299, #302). Save the current A-B loop with Shift+S
  or the bookmark button on the loop card, pick one from the menu, and step
  through them with Shift+N and Shift+P. Each song keeps up to 20, with
  rename and delete, and the library row says how many are saved.
- Open the song being separated at any time (#300, #303). It can now be
  opened from the library while it separates, even while another song plays;
  it plays the part that is ready and the rest follows. Leaving it does not
  stop its separation, and it can be opened again.
- Choose a separation model by what you want (#301, #304). The import and
  Preferences lists are grouped by stems and ordered quickest first
  ("2 stems: vocals + other, fast", "best vocals", "4 stems, fast",
  "4 stems", "6 stems, adds guitar and piano"), and a hint under the list
  gives the stems, speed relative to 4 stems, the model, and the download
  size. Download sizes are decimal MB everywhere (RoFormer is 464 MB, not
  443), and the download prompt and progress text use the same wording.

## [v3.4.0](https://github.com/cyanidesayonara/stemma/releases/tag/v3.4.0) - 2026-12-02

- Two new separation models in the import dialog, both on the GPU through
  DirectML with CPU fallback (#28):
  - "4-stem fast (SCNet)": SCNet Small, a 23 MB download (#290, #294).
  - "2-stem HQ (RoFormer)": Mel-Band RoFormer, an optional 464 MB download
    (the dialog shows it as 443 MB, counted in MiB) for cleaner vocals and
    backing (#291).
  - On the test machine a 5:13 song took about 35 s with SCNet Small,
    46 s with the standard 4-stem model, and about 2 minutes with
    RoFormer.
- Play a song while it separates (#13, #292, #293). With nothing open, the
  song opens as soon as its first part is separated. The waveform hatches
  the part that is not separated yet, and playback waits there with
  "Waiting for separation..." until the next part arrives. Chords, sections,
  recording, and export become available when separation finishes.
- The low-memory warning before an import is estimated per model and counts
  the player's copy of the stems; every model is checked now (#293).
- The website is also in Spanish and Catalan (#289). The Store listing
  stays in English for now.
- A setlist or queue that reaches the song already open no longer stays on
  that song's loop (#286).
- The Store screenshots show a setlist and the play queue (#287).

## [v3.3.0](https://github.com/cyanidesayonara/stemma/releases/tag/v3.3.0) - 2026-11-27

- The 4-stem and 6-stem HTDemucs models now run on the GPU through
  DirectML, with CPU fallback. stemma patches a DirectML-compatible copy of
  each model once and reuses it (#125, #282).
- Faster separation: STFT, iSTFT, resampling, overlap-add,
  and post-processing were rewritten, and on DirectML the CPU work for one
  segment overlaps inference on the next. On an RTX 4070 Ti, a 5-minute
  song separates in about 43 s with 4 stems and 52 s with 6 stems, 2.5x
  and 2.9x faster than with DirectML inference alone (#283). CPU-only
  separation gains less, because inference dominates there.

## [v3.2.1](https://github.com/cyanidesayonara/stemma/releases/tag/v3.2.1) - 2026-11-26

- Fixes a Microsoft Store (MSIX) startup issue where songs imported in the
  Store build could be dropped from the library index when an older
  unvirtualized `%LOCALAPPDATA%\stemma\songs` folder also existed on disk
  (#279).

## [v3.2.0](https://github.com/cyanidesayonara/stemma/releases/tag/v3.2.0) - 2026-11-25

- Setlists: put songs in order for a lesson or a gig, drag to reorder, and
  play them through. Browsing another setlist or tag does not change what
  plays next.
- Tags and a practice status (learning, practicing, ready) for each song;
  search finds tags, and the library filters by setlist or tag.
- A play queue, apart from the library: Play Next and Add to Queue from a
  song's menu, reorderable, shown with Q. It survives a restart.
- Each song keeps its own loop, speed, and pitch, shown on its row. A song
  that starts by autoplay gets its loop points back but does not loop, so a
  setlist or queue moves on.
- Select several songs with Ctrl+click, Shift+click, or Ctrl+A to queue,
  tag, add to a setlist, export, or remove them together. Batch export
  writes one mix per song or separate stem files, with a choice of stems.
- Import several files at once: choose or drop them, and they share an
  artist and a model.
- Windows "Make text bigger" now applies throughout the app.
- The startup splash can be skipped with a click or a key, and the logo
  animations follow the Windows animation setting. Tab order follows the
  layout of the window.
- The Store package declares the microphone, which packaged apps need for
  recording.
- Experimental song sections no longer cut full-length songs into too many
  short pieces. Saved songs are analysed again once, when first opened.
- Right-clicking a song in the library no longer opens it, and opening a
  song no longer leaves the Loop button showing the previous song's state.
- YouTube import uses a newer yt-dlp (2026.11.23).
- The library file has a new format, upgraded on first launch. v3.1 or
  older treats the upgraded file as damaged: it keeps a backup and rebuilds
  the library from the song folders, without titles, artists, or setlists.

## [v3.1.0](https://github.com/cyanidesayonara/stemma/releases/tag/v3.1.0) - 2026-11-22

- A chord lane under the stem waveforms: the whole song's chords on the
  waveform's timeline, plus the current bar and the next seven large enough
  to read ahead while playing. Click a chord to jump to it; View > Chord
  Lane hides it.
- Song sections (experimental): a ruler above the waveforms splits the song
  into sections on its bar lines, with the same letter for sections that
  sound alike. Click one to jump to it; double-click it, or press Shift+L,
  to loop it on its bar lines. Saved songs are analysed again once,
  when first opened.
- YouTube import keeps working with YouTube's JavaScript checks: stemma now
  ships its own small JavaScript runtime (QuickJS-ng) for yt-dlp.
- Losing the audio output device during playback (a headset unplugged)
  pauses and says so, instead of appearing to play on.
- A recorded take that comes back silent, usually because Windows blocks
  microphone access, is kept with a warning that points to the setting.
- Keyboard and screen readers: the waveform is a Tab stop announced as the
  playback position, with the loop points; Ctrl+O imports a song, Ctrl+,
  opens Preferences, and Ctrl+Q quits.
- Safer files: an export that fails leaves no partial file; a data folder
  on a disconnected drive is kept for next time instead of being forgotten;
  the library keeps its songs when its folder moves or its index is locked.
- Recorded takes no longer change the song's detected key, tempo, chords,
  and sections: detection listens to the song's own stems only.
- Seeking at a changed speed or pitch no longer stutters, and the first
  window opens larger.
- Quitting with a take that could not be saved asks first, the logo sounds
  play again, the logo now ends the transport row, and the About dialog
  credits the author.

## [v3.0.0](https://github.com/cyanidesayonara/stemma/releases/tag/v3.0.0) - 2026-11-19

- A new practice cockpit: a stacked waveform with one colored lane per stem
  (muted stems dim in place), the practice controls grouped into Loop and
  Trainer, Speed and Pitch, and Metronome and Count-in cards, and key, chord,
  and tempo in one readout strip.
- Speed and pitch apply live while the song plays, at the song's own level,
  instead of rendering first.
- While a song separates, the empty player shows its progress and time left.
- A new app icon, Store art, and stronger contrast in both themes; the whole
  app works from the keyboard, and controls have names for screen readers.
- Safer imports and downloads: files are checked before import, MP3s decode
  in full (header-less VBR files used to import truncated), every model
  download asks first (the beat model included), and a damaged model is
  replaced. An offline beat-model failure no longer stalls each song load.
- Export Mix exports the stems you hear, at the original speed and pitch.
- A damaged library file no longer removes songs, an interrupted import is
  cleaned up on the next launch, quitting during a separation asks first,
  and errors are readable, with details in a log file.
- Recording without a microphone turns recording off and keeps playing.
- Fixes: rapid loop-point changes no longer crash, the chord readout follows
  the pitch shift, the synced metronome keeps the real tempo, and a YouTube
  download that fails once is retried.
- A website with a playable mixer demo:
  https://cyanidesayonara.github.io/stemma/

## [v2.6.0](https://github.com/cyanidesayonara/stemma/releases/tag/v2.6.0) - 2026-07-31

- Added DirectML-capable MDX two-stem separation with automatic CPU fallback.
- Moved imports and separation onto a background queue so the UI stays usable.
- Hardened model download checksums, async stem loading, lifecycle safety, and
  packaged release diagnostics.

## [v2.5.0](https://github.com/cyanidesayonara/stemma/releases/tag/v2.5.0) - 2026-07-26

- Added Loop Trainer speed ramps for A-B loop practice.
- Added pitch shift and key transposition.
- Shipped the v2.4.1 recording, callback, export, download, library, and
  lifecycle stability pass.

## [v2.3.0](https://github.com/cyanidesayonara/stemma/releases/tag/v2.3.0) - 2026-04-17

- Added library playback controls, master volume, revised keyboard
  shortcuts, and UI/session polish.

## [v2.2.0](https://github.com/cyanidesayonara/stemma/releases/tag/v2.2.0) - 2026-04-14

- Added real-time major/minor chord display and beat_this beat/downbeat
  analysis.
- Improved worker lifecycle and light-theme detection badges.

## [v2.1.0](https://github.com/cyanidesayonara/stemma/releases/tag/v2.1.0) - 2026-04-03

- Added metronome beat-sync nudge, recording-session state, and transport,
  library, and volume-control polish.

## [v2.0.5](https://github.com/cyanidesayonara/stemma/releases/tag/v2.0.5) - 2026-04-02

- Added automatic tempo/key detection and beat-synced metronome support.

## [v2.0.4](https://github.com/cyanidesayonara/stemma/releases/tag/v2.0.4) - 2026-03-31

- Shipped UI, theme, mixer-state, branding, and Store-asset polish.

## [v2.0.3](https://github.com/cyanidesayonara/stemma/releases/tag/v2.0.3) - 2026-03-30

- Reduced separation peak memory use for Store certification.
- Added preflight memory checks and clearer ONNX out-of-memory errors.

## [v2.0.2](https://github.com/cyanidesayonara/stemma/releases/tag/v2.0.2) - 2026-03-27

- Added clean ONNX session fallback when DirectML initialization fails.
- Improved ONNX and memory-related import errors.

## [v2.0.1](https://github.com/cyanidesayonara/stemma/releases/tag/v2.0.1) - 2026-03-27

- Fixed splash/logo timing and Microsoft Store audio behavior.
- Added Store listing assets.

## [v2.0.0](https://github.com/cyanidesayonara/stemma/releases/tag/v2.0.0) - 2026-03-27

- Added the redesigned interface, per-stem waveforms, recording alignment,
  export options, animated startup, and MSIX distribution.

## [v1.2.0](https://github.com/cyanidesayonara/stemma/releases/tag/v1.2.0) - 2026-03-26

- Added full-duplex play-along recording, multiple takes, input-device
  selection, and manual timing offset.

## [v1.1.0](https://github.com/cyanidesayonara/stemma/releases/tag/v1.1.0) - 2026-03-26

- Added session persistence, metronome, count-in, loop-aware transport, and
  the keyboard-shortcuts dialog.

## [v1.0.0](https://github.com/cyanidesayonara/stemma/releases/tag/v1.0.0) - 2026-03-24

- Shipped the initial Windows desktop release with local ONNX stem
  separation, multi-track playback, library, export, YouTube import,
  waveform, practice controls, themes, preferences, and portable packaging.
