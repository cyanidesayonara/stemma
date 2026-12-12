# Roadmap

Latest stable release: **v3.7.0**.

This document is intentionally short. GitHub issues hold acceptance criteria,
discussion, and live status; `../CHANGELOG.md` records only shipped releases.
Version groupings below describe the intended sequence, not a promise of
scope or date.

## v2.6 -- stability and release hardening (shipped)

- [#137: v2.6 stability and release hardening](https://github.com/cyanidesayonara/stemma/issues/137)
  — DirectML/runtime truth, correctness and lifecycle work, generation-safe
  background loading, reproducible release validation, and Store listing
  automation ([#134](https://github.com/cyanidesayonara/stemma/issues/134)).

## v3.0 -- practice cockpit (shipped)

- [#131: practice cockpit interface](https://github.com/cyanidesayonara/stemma/issues/131)
  — the recomposition (stacked stem lanes, practice cards, song readout
  strip, anchored transport), released in v3.0.0, with follow-up fixes
  found by rendering the window in PRs
  [#153](https://github.com/cyanidesayonara/stemma/pull/153) (layout) and
  [#156](https://github.com/cyanidesayonara/stemma/pull/156) (mute/solo
  button feedback).
- [#159: acceptance pass and release checklist](https://github.com/cyanidesayonara/stemma/issues/159)
  — one hands-on pass on the merged build, then screenshots
  ([#146](https://github.com/cyanidesayonara/stemma/issues/146)),
  changelog, tag, and Store submission.

## v3.1 -- song structure and chord lane (shipped)

- [#133: song sections and scrolling chord lane](https://github.com/cyanidesayonara/stemma/issues/133)
  — released in v3.1.0: a chord lane with an overview row and an
  eight-bar read-ahead row under the stem lanes, and experimental song
  sections with snap-to-section loops, both built on the existing
  beat/chord analysis.
- [#188: post-3.0 robustness and accessibility](https://github.com/cyanidesayonara/stemma/issues/188)
  and [#237: post-3.0 audit](https://github.com/cyanidesayonara/stemma/issues/237)
  — output-device loss, the bundled YouTube JavaScript runtime, silent-take
  warning, atomic exports, data folder on a disconnected drive, menu
  accelerators, and an accessible waveform shipped in v3.1.0. The remaining
  items in #188 (Tab order, skippable splash and reduced motion, Windows
  text scaling, and the yt-dlp update plan and automation) shipped in
  v3.2.0 and #188 is closed; #237 is closed after verifying microphone
  recording in the Store build.

## v3.2 -- library and setlists (shipped)

- [#132: library, setlists, and play queue](https://github.com/cyanidesayonara/stemma/issues/132)
  — released in v3.2.0: tags and setlists, a play queue, practice state per song,
  batch actions, multi-file import, and the library schema migration.
- [#279: Store (MSIX) virtualized song paths](https://github.com/cyanidesayonara/stemma/issues/279)
  — fixed in v3.2.1 so Store-imported songs load cleanly when an
  unvirtualized `%LOCALAPPDATA%\stemma\songs\` folder also exists.
- [#272: acceptance pass and release checklist](https://github.com/cyanidesayonara/stemma/issues/272)
  — the hands-on pass on the merged build, and the release steps.

## v3.3 -- GPU separation for every model (shipped)

- [#125: DirectML-compatible HTDemucs exports](https://github.com/cyanidesayonara/stemma/issues/125)
  — released in v3.3.0: `src/htdemucs_dml.py` writes a cached `.dml.onnx`
  sidecar (1D `ConvTranspose`, `Reshape(allowzero=1)`, and `Split` patched)
  so 4/6-stem separation runs on DirectML, with CPU fallback.
- [#283: faster separation pipeline](https://github.com/cyanidesayonara/stemma/pull/283)
  — released in v3.3.0: batched `scipy.fft` STFT/iSTFT, `soxr` resampling,
  and DirectML inference overlapped with CPU post-processing.

## v3.4 -- separation tiers and progressive playback (shipped)

- [#28: separation model tiers](https://github.com/cyanidesayonara/stemma/issues/28)
  — released in v3.4.0: SCNet Small as a fast 4-stem tier
  ([#290](https://github.com/cyanidesayonara/stemma/pull/290), with its STFT
  conventions corrected in
  [#294](https://github.com/cyanidesayonara/stemma/pull/294)) and Mel-Band
  RoFormer as an opt-in high-quality 2-stem tier
  ([#291](https://github.com/cyanidesayonara/stemma/pull/291)).
- [#13: progressive playback while separating](https://github.com/cyanidesayonara/stemma/issues/13)
  — released in v3.4.0: a separating song plays as its chunks arrive
  ([#292](https://github.com/cyanidesayonara/stemma/pull/292), follow-ups in
  [#293](https://github.com/cyanidesayonara/stemma/pull/293)).
- Spanish and Catalan website
  ([#289](https://github.com/cyanidesayonara/stemma/pull/289)). The
  Spanish and Catalan Store listing text is ready
  ([#288](https://github.com/cyanidesayonara/stemma/pull/288)) but not live
  until those languages are added to the product in Partner Center; the app
  itself stays English for now.
- [#295: acceptance pass and release checklist](https://github.com/cyanidesayonara/stemma/issues/295).

## v3.5 -- practice and model choice (shipped)

- [#299: named loops per song](https://github.com/cyanidesayonara/stemma/issues/299)
  — released in v3.5.0: a bookmark menu on the loop card, Shift+S to save,
  Shift+N / Shift+P to step between saved loops
  ([#302](https://github.com/cyanidesayonara/stemma/pull/302)).
- [#300: open the song being separated at any time](https://github.com/cyanidesayonara/stemma/issues/300)
  — released in v3.5.0: the running separation fills a buffer from its first
  chunk, so it can be opened from the library even while another song plays
  ([#303](https://github.com/cyanidesayonara/stemma/pull/303)).
- [#301: choose a separation model by what you want](https://github.com/cyanidesayonara/stemma/issues/301)
  — released in v3.5.0: models listed by stems and speed, with a hint that
  gives the speed, the model, and the download size, and decimal-MB sizes
  everywhere ([#304](https://github.com/cyanidesayonara/stemma/pull/304)).
- [#305: acceptance pass and release checklist](https://github.com/cyanidesayonara/stemma/issues/305).

## v3.6 -- mixing, sections, panels, and Linux (shipped)

- [#308: Linux desktop release (AppImage)](https://github.com/cyanidesayonara/stemma/issues/308)
  -- released in v3.6.0: Linux desktop support, AppImage release build, and
  itch.io publishing ([#312](https://github.com/cyanidesayonara/stemma/pull/312),
  [#313](https://github.com/cyanidesayonara/stemma/pull/313),
  [#314](https://github.com/cyanidesayonara/stemma/pull/314)).
- [#315: terminal UI and headless CLI](https://github.com/cyanidesayonara/stemma/issues/315)
  -- released in v3.6.0: `main.py --tui` (bundled in the Linux AppImage) and
  `main.py separate` over the shared backend
  ([#316](https://github.com/cyanidesayonara/stemma/pull/316),
  [#317](https://github.com/cyanidesayonara/stemma/pull/317),
  [#324](https://github.com/cyanidesayonara/stemma/pull/324)).
- [#309: editable song sections](https://github.com/cyanidesayonara/stemma/issues/309)
  -- released in v3.6.0: rename, drag boundaries on the bar grid, split,
  merge, and reset per song ([#318](https://github.com/cyanidesayonara/stemma/pull/318)).
- [#310: per-stem pan and simple EQ](https://github.com/cyanidesayonara/stemma/issues/310)
  -- released in v3.6.0: stereo balance and three-band EQ per stem, live and
  in Export Mix, remembered per song
  ([#319](https://github.com/cyanidesayonara/stemma/pull/319)).
- [#320: View-menu panel hiding](https://github.com/cyanidesayonara/stemma/issues/320)
  -- released in v3.6.0: hide or show the readout strip and practice cards
  from View or right-click, with single-row card room loan
  ([#321](https://github.com/cyanidesayonara/stemma/pull/321)).
- [#328: acceptance pass and release checklist](https://github.com/cyanidesayonara/stemma/issues/328).

## v3.7 -- consolidation (shipped)

No new features: fixes, release hardening, and a release with a real
acceptance pass ([#342](https://github.com/cyanidesayonara/stemma/issues/342)).

- [#326](https://github.com/cyanidesayonara/stemma/issues/326): the player
  fits a 900x600 window at 150% text
  ([#341](https://github.com/cyanidesayonara/stemma/pull/341)).
- [#336](https://github.com/cyanidesayonara/stemma/pull/336): Windows moves
  to `onnxruntime-windowsml` (DirectML), Linux to `onnxruntime` 1.32.0.
- [#335](https://github.com/cyanidesayonara/stemma/pull/335): the Linux
  release builds on Ubuntu 22.04 from a hash-locked set, with a glibc 2.35
  floor.
- [#338](https://github.com/cyanidesayonara/stemma/pull/338) and
  [#339](https://github.com/cyanidesayonara/stemma/pull/339): AppStream
  metadata for Flathub, SignPath signing for `stemma.exe` once configured,
  and the unsigned MSIX removed from the GitHub Release.
- [#337](https://github.com/cyanidesayonara/stemma/pull/337): startup
  notices stay shut in tests, and Linux development setup is documented.

## Upcoming

- [#308: Linux desktop release (AppImage)](https://github.com/cyanidesayonara/stemma/issues/308)
  -- the real-desktop check (PipeWire/PulseAudio playback and recording,
  Qt theming and DPI, CPU separation), part of the v3.7 acceptance pass.

## Deferred

- [#311: standalone Android app (on-device separation)](https://github.com/cyanidesayonara/stemma/issues/311)
  and its plan and feasibility spike
  ([#334](https://github.com/cyanidesayonara/stemma/issues/334)) -- dropped
  for now, not planned. The plan in #334 stays as the starting
  point if Android is picked up again.
