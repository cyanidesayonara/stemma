# Development guide

This is the canonical local-development and validation guide for stemma.
Architecture is documented in `../PROJECT.md`; release operations are
documented in `store-release-pipeline.md`.

## Supported environments

- Windows 10 or 11
- Linux x86_64 (the AppImage is built on Ubuntu); separation runs on the
  CPU there
- Python 3.14 for normal local development
- Python 3.12 for CI and release-lock generation
- No PyTorch. ONNX inference uses the `onnxruntime-windowsml` distribution
  on Windows (DirectML and CPU providers) and mainline `onnxruntime` on
  Linux. Both install the `onnxruntime` import package, so never install
  two of them, or `onnxruntime-directml`, in the same environment.

Use a virtual environment. Keep runtime and development dependencies
separate so packaging does not accidentally depend on test-only packages.

## Setup

Windows:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

A venv made before the move to `onnxruntime-windowsml` still has
`onnxruntime-directml`. Both own the same `onnxruntime` package folder, so
uninstalling one after installing the other deletes files the other needs.
Remove the old runtime once, before installing the requirements:

```powershell
python -m pip uninstall -y onnxruntime-directml onnxruntime
python -m pip install -r requirements.txt
```

Linux (Debian or Ubuntu; PortAudio is needed for playback, and the Qt
libraries for the window and offscreen tests):

```bash
sudo apt install python3-venv libportaudio2 libsndfile1 libegl1 libgl1 \
  libxkbcommon0 libxkbcommon-x11-0 libxcb-cursor0 libdbus-1-3 libfontconfig1
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

The commands below are written for PowerShell. On Linux, use
`export NAME=value` for `$env:NAME = "value"`, and `/` in paths.

Run the application from the repository root:

```powershell
python main.py
```

Runtime data defaults to `%LOCALAPPDATA%\stemma` on Windows and
`$XDG_DATA_HOME/stemma` (`~/.local/share/stemma`) on Linux. A
repository-local `data/` directory is legacy development data and is
migrated only when the user data directory is new.

Settings (theme, session, window, preferences) live in the registry under
`HKCU\Software\stemma\stemma` on Windows and in
`~/.config/stemma/stemma.conf` on Linux. To run from source without touching the
settings of a stemma you also use day to day, point them at a file:

```powershell
$env:STEMMA_SETTINGS_FILE = "$PWD\build\dev-settings.ini"
python main.py
```

The test suite and `scripts/render_ui_review.py` do this automatically.
Packaged and Store builds ignore the variable.

## Release dependency lock

`requirements-release.in` is the human-maintained release input.
`requirements-release.txt` is the fully pinned, hash-checked Windows/Python
3.12 lock used by the release workflow.

Regenerate it on Windows with Python 3.12:

```powershell
py -3.12 -m venv .venv-release
.\.venv-release\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install "pip-tools>=7.6.0"
python -m piptools compile --allow-unsafe --generate-hashes --index-url=https://pypi.org/simple --output-file=requirements-release.txt --strip-extras requirements-release.in
python -m pip install --require-hashes -r requirements-release.txt
```

Review dependency and hash changes before committing the regenerated lock.
Do not hand-edit transitive pins.

The Linux AppImage has its own lock, `requirements-release-linux.txt`,
compiled from `requirements-release-linux.in` (the Windows inputs plus
`requirements-tui.txt`). pip-compile resolves `onnxruntime` and the
Windows-only packages where it runs, so compile it on Linux with Python
3.12, after the Windows lock. Every package the two share must have the
same version, which `tests/test_dependency_locks.py` checks. ONNX Runtime
is the exception: the Windows lock pins `onnxruntime-windowsml` and the
Linux lock mainline `onnxruntime`, each at its `requirements.txt` version,
so moving the Linux one takes `--upgrade-package "onnxruntime==X.Y.Z"`:

```bash
python3.12 -m venv .venv-release-linux
. .venv-release-linux/bin/activate
python -m pip install --upgrade pip
python -m pip install "pip-tools>=7.6.0,<8"
python -m piptools compile --allow-unsafe --generate-hashes --index-url=https://pypi.org/simple --output-file=requirements-release-linux.txt --strip-extras --upgrade-package "NAME==X.Y.Z" requirements-release-linux.in
python -m pip install --require-hashes -r requirements-release-linux.txt
```

pip-compile keeps the pins already in the output file, so pass one
`--upgrade-package` for each shared package whose version moved in the
Windows lock (the test names them). To build the Linux lock from scratch,
copy `requirements-release.txt` over it first and compile without
`--upgrade-package`; the Linux-only packages then resolve to their newest
allowed versions.

The Linux release job builds on `ubuntu-22.04` so the AppImage runs on
glibc 2.35 and newer (Ubuntu 22.04, Debian 12), and
`scripts/check_glibc_floor.py` fails the build if any bundled file needs a
newer glibc. `scripts/build_appimage.sh` pins `appimagetool` and the type2
runtime to tagged releases with their SHA-256, and the release workflow
pins `butler` the same way. To move one, take the new release's asset, run
`sha256sum` on it, and update the version and checksum together.

## Keeping YouTube import working

YouTube changes how it serves video every few weeks, and `yt-dlp` follows
with a release. A stemma release freezes three pieces into the package:

- `yt-dlp`, pinned in `requirements-release.txt` (`requirements.txt` only
  sets a floor).
- `yt-dlp-ejs`, the challenge-solver scripts. Each `yt-dlp` release names
  the exact version it expects in its `default` extra, and checks the
  scripts' hashes: any other version logs "Hash mismatch on challenge
  solver" and is skipped. `requirements.txt` lists plain `yt-dlp` without
  that extra, so pip-compile does not see the pin, and the version has to
  be chosen by hand (see step 1). `tests/test_dependency_locks.py` keeps
  the `requirements.txt` range on the locked minor version.
- QuickJS-ng, the JavaScript runtime that runs those scripts. Its version
  and SHA-256 are in `scripts/fetch_js_runtime.py`. The release workflow
  checks the frozen diagnostics line
  `YouTube JS runtime: quickjs-ng X (yt-dlp-ejs Y)`.

An installed stemma cannot update these on its own, so an old release
eventually stops importing from YouTube.

### Decisions

- **Update by releasing stemma, never by updating `yt-dlp` inside the app.**
  - The app does not download or replace `yt-dlp`.
  - It does not enable `yt-dlp`'s remote solver components
    (`ejs:github`, `ejs:npm`).
  - Both would run code that is not in the signed, certified package, and
    stemma stays local-only. `scripts/smoke_youtube_download.py` already
    fails on a "remote component" warning.
- **The vehicle is a patch release** (`vX.Y.Z`) that changes only the lock
  and anything the new versions need. Store installs update on their own.
  ZIP users get it from the GitHub Release.
- **The user-facing message stays.** A format failure already reads
  "YouTube changed how this video is served. Try again later, or update
  stemma." (`MSG_YT_FORMAT` in `src/import_messages.py`). Under this plan,
  that advice is correct.

### Routine

1. **Every release** refreshes the three pieces before it is tagged.
   Substeps 1 to 3 are automated:
   - Run the "Refresh yt-dlp lock (manual)" workflow from `main` (see
     "Automated checks"). It opens its own pull request, to merge before
     the release prep PR.
     A second job compiles the Linux lock on Linux, on the same branch.
   - Or run `python scripts/refresh_ytdlp_lock.py` on Windows with Python
     3.12 and pip-tools, inside the release prep PR, then
     `python scripts/refresh_ytdlp_lock.py --lock linux --yt-dlp YYYY.M.D`
     on Linux. It refuses an older yt-dlp than the locked one unless given
     `--allow-downgrade`.

   By hand:
   1. Find the newest `yt-dlp` on PyPI. Its `default` extra names the
      `yt-dlp-ejs` version it expects: the `Requires-Dist: yt-dlp-ejs==...`
      line on its PyPI page or in the installed METADATA.
   2. If that is a new `yt-dlp-ejs` minor version, move the
      `requirements.txt` range to it first. Otherwise the compile cannot
      reach it.
   3. Compile the lock with both versions given exactly:

      ```powershell
      python -m piptools compile --allow-unsafe --generate-hashes --index-url=https://pypi.org/simple --output-file=requirements-release.txt --strip-extras --upgrade-package "yt-dlp==YYYY.M.D" --upgrade-package "yt-dlp-ejs==X.Y.Z" requirements-release.in
      ```

      Then compile `requirements-release-linux.txt` from
      `requirements-release-linux.in` on Linux with the same two
      `--upgrade-package` flags.

   4. If the `yt-dlp-ejs` release notes ask for a newer QuickJS-ng, or
      `yt-dlp` drops support for the current one, update
      `scripts/fetch_js_runtime.py`: the version, URL, and SHA-256 from the
      QuickJS-ng release page.
   5. Run `python main.py --diagnostics`, and run the YouTube smoke test
      with a manual `workflow_dispatch` of CI.
2. **Every week** the scheduled CI run (Mondays) runs `youtube-smoke-test`
   against the lock on `main`.
   - That is what users have installed only while `main`'s lock matches
     the latest release. Once a lock refresh merges, ship it as a patch
     release promptly, so the two do not drift apart.
   - A red smoke test while the fast `test` job is green means the locked
     `yt-dlp` no longer works.
   - GitHub emails scheduled-run failures to whoever last changed the
     workflow's schedule, or re-enabled the workflow. Make sure that is the
     maintainer, or watch the Actions tab.
   - In a public repository, GitHub disables scheduled workflows after 60
     days with no repository activity, without warning. A quiet stretch is
     exactly when `yt-dlp` drift builds up. After a pause in development,
     check that the CI workflow is still enabled.
3. **When the smoke test goes red:**
   1. Re-run it once first. "Sign in to confirm you're not a bot", 403s,
      and timeouts can come from GitHub's runner IP addresses rather than
      from a real change at YouTube.
   2. Check whether the newest `yt-dlp` fixes it. In a throwaway venv,
      install the release lock, then `pip install -U "yt-dlp[default]"`
      (which brings the matching `yt-dlp-ejs`). Run
      `python scripts/fetch_js_runtime.py`, then
      `python scripts/smoke_youtube_download.py`. Without the fetched
      QuickJS-ng, the smoke test fails with "QuickJS challenge solver was
      not invoked".
   3. If it passes, open a `fix:` PR with the step 1 lock refresh.
      - Note the YouTube fix in `CHANGELOG.md` and the Store What's new.
      - Ship a patch release through the normal release and Store
        pipeline.
   4. If the newest `yt-dlp` fails too, YouTube is ahead of `yt-dlp`.
      - Wait for an upstream release, and re-run the smoke test with
        `workflow_dispatch`.
      - Nothing in stemma needs to change until then.

### Automated checks

These checks run after the locked smoke test, even when it fails, and only
warn. They never fail the job (#260).

- **Canary.** `youtube-smoke-test` ends by upgrading `yt-dlp` to the newest
  release, installing the `yt-dlp-ejs` version it names
  (`scripts/check_ytdlp_lock_age.py --print-expected-ejs`), and running the
  smoke test again. The rest of the release lock stays, as in a lock
  refresh. A `yt-dlp canary` notice or warning in the run summary, naming
  the version it tested, answers step 3.2.
- **Lock age.** `scripts/check_ytdlp_lock_age.py --open-issue` compares
  the PyPI upload dates of the locked and the newest `yt-dlp`. When the lock
  is more than 60 days behind, it warns and opens a "yt-dlp release lock is
  behind" issue. If one is open, it retitles it and comments only when a
  newer release has come out since. The issue stays visible even if the
  schedule pauses later. Run it locally without `--open-issue`.
- **Lock-ejs test.** `tests/test_dependency_locks.py` checks that the
  locked `yt-dlp-ejs` is the one the locked `yt-dlp`'s `default` extra
  names. It runs wherever the installed `yt-dlp` is the locked one, as in
  CI, and skips elsewhere.

- **Lock refresh.** The "Refresh yt-dlp lock (manual)" workflow
  (`.github/workflows/refresh-ytdlp-lock.yml`) runs from `main` on
  `windows-latest` with Python 3.12, because this lock must be compiled on
  Windows. Leave the version input empty for
  the newest yt-dlp.
  - `scripts/refresh_ytdlp_lock.py` reads the `yt-dlp-ejs` version from
    the release's `default` extra on PyPI. It moves the `requirements.txt`
    range if the minor version changes, and compiles the lock with both
    versions pinned.
  - The workflow checks that the new lock installs and that
    `tests/test_dependency_locks.py` passes. It then pushes
    `chore/refresh-yt-dlp-<version>` and opens a pull request.
  - A second job, on `ubuntu-22.04`, compiles the Linux lock with the
    same two versions, checks it the same way, and pushes it to that
    branch. It then starts CI on the branch with `workflow_dispatch`,
    since a push made with `GITHUB_TOKEN` starts no workflow itself.
  - If the repository does not allow Actions to open pull requests, the
    run summary links to the compare page instead.
  - QuickJS-ng is not touched. The pull request lists what is left to
    check before merging.

## Testing

Qt tests should use the offscreen platform for deterministic headless runs:

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
```

`tests/conftest.py` sets `STEMMA_NO_STARTUP_DIALOGS=1`, so a `MainWindow`
never opens its modal startup notices (no audio output, data folder reset,
library recovered) during a run. Without it, a machine with no output
device aborted the suite unless `CI=true` was set.

Run the complete fast suite used by PR CI:

```powershell
python -m pytest -m "not slow and not hardware"
```

Run focused tests while developing:

```powershell
python -m pytest tests/test_library.py
python -m pytest tests/test_diagnostics.py
```

Slow-model tests are scheduled/manual in CI rather than run on every PR.
To run them locally, obtain the integrity-checked model cache, inspect the
available providers, then run the slow non-hardware slice:

```powershell
python -m scripts.cache_slow_test_models
python main.py --diagnostics
python -m pytest -m "slow and not hardware"
```

Hardware playback requires speakers or an audio device and a real song:

```powershell
$env:STEMMA_TEST_SONG = "C:\path\to\song.mp3"
python -m pytest -m hardware
```

Do not convert slow-model or hardware tests into unmarked PR tests.

## Verification tiers

Each kind of check happens where it is cheapest, so that human testing is
spent only on what nothing else can judge.

1. **Automated tests, every PR.** Ruff and the fast suite run in PR CI,
   except for drafts and for PRs that change only root `*.md` files or
   `docs/` (see "Going easy on GitHub" in `../AGENTS.md`). A merge to
   `main` does not run them again; a version tag does.
   Slow-model tests run weekly and on demand; hardware tests run locally.
2. **Rendered UI review, every PR that changes `src/ui/`.** Layout
   regressions only show in a styled, rendered window, which the fast suite
   never builds. Render one and inspect it before opening the PR:

   ```powershell
   python scripts/render_ui_review.py --out build/ui-review/branch
   ```

   This renders the real `MainWindow` with a generated song in four states
   (empty, loaded, active practice with an A-B loop and a muted stem, and
   the song playing while it separates, waiting at the separated edge), at
   900x600, 1366x768, and 1920x1080, in both themes. Output is PNGs plus
   `index.html` under `build/ui-review/`. Use `--stems 2` or `--stems 6`
   for the two- or six-stem layout, and render `main` into a second
   directory to compare. The renderer uses a private data directory and
   never touches your library. Say in the PR what was checked.
3. **Human acceptance pass, once per release.** Some things only a person
   can judge: how speed and pitch renders sound, playback and metronome
   sync, recording through a real interface, separation quality and GPU
   use on real songs, and whether the app feels right in use. These checks
   are collected in the release issue and done in one sitting before
   tagging, not per PR. A PR that needs one lists it under Testing.

## Lint

Ruff checks syntax, undefined names, and import correctness:

```powershell
python -m ruff check .
```

The maintained selection is in `pyproject.toml`. Fix real findings rather
than adding broad suppressions.

## Diagnostics

Source diagnostics report the branch build version, ONNX Runtime version,
and available execution providers without opening the GUI:

```powershell
python main.py --diagnostics
```

The release workflow runs the frozen executable with
`--diagnostics-file`. A valid DirectML release must report
`DmlExecutionProvider` for cached models when DirectML is available;
the progress signals of all four separation workers (HTDemucs, MDX,
SCNet, and RoFormer) separately report whether a particular session
selected `DirectML GPU` or `CPU fallback`. Diagnostics resolve HTDemucs
and SCNet models through their cached `.dml.onnx` DirectML sidecar and
skip listing `*.dml.onnx` as duplicate entries. On Linux every cached
model selects `CPUExecutionProvider`; the available-provider list also
shows `AzureExecutionProvider`.

## Terminal UI and command line

Two source-run entry points work without the Qt window (#315). Both take
the GUI's single-instance lock, so neither runs while stemma is open.

```powershell
python main.py separate song.mp3 --model scnet_small --title "Song"
python main.py --tui
```

- `separate FILE` adds the file to the library and separates it with
  `--model` (`htdemucs` by default; `--help` lists the five), printing
  progress. A missing model downloads after a yes/no prompt, or straight
  away with `--yes`; without a terminal and without `--yes` it stops.
  Ctrl+C cancels, and a failed or cancelled separation rolls the library
  row back, as the GUI does.
- `--tui` is a [Textual](https://textual.textualize.io/) front end over the
  same library, player, and separation queue (`src/tui/`). A Textual timer
  pumps a headless `QCoreApplication`, so the Qt threads' signals arrive as
  they do in the GUI. Keys: Enter opens the highlighted song, Space plays,
  `s` stops, Left and Right seek 5 s, Shift+Up and Shift+Down step the
  speed presets, Shift+Left and Shift+Right change the pitch, `a`, `b`,
  and `l` set and toggle the loop, `1`-`6` mute stems (terminals cannot
  send the GUI's Ctrl+1-6), `[` and `]` pick a stem, `o` solos it, `-` and
  `+` change its volume, `,` and `.` the master volume, `n` and `p` open the
  next and previous song, `/` searches, `i` imports, Delete cancels the
  highlighted song's separation, and `q` quits.
- `textual` is pinned in `requirements-tui.txt`, which `requirements-dev.txt`
  includes. The Linux build bundles it, so `./stemma-x86_64.AppImage --tui`
  works from a terminal; the release job checks that the frozen build
  reports `Terminal UI: textual ... (rendered)` in its diagnostics, which
  imports every TUI widget and draws a waveform headless. The Windows build
  is a windowed executable with no terminal, so `stemma.spec` excludes
  `textual` and `rich` there and diagnostics report `not bundled`. It is not
  in `requirements.txt` or the Windows release lock; `--tui` without it
  says how to install it.

## Packaging

Fetch the SHA-256 verified QuickJS-ng executable and build the one-folder
application:

```powershell
python scripts/fetch_js_runtime.py
python -m PyInstaller --clean --noconfirm stemma.spec
```

Smoke-test frozen diagnostics:

```powershell
.\dist\stemma\stemma.exe --diagnostics-file dist\frozen-diagnostics.txt
```

Build the MSIX after the one-folder build exists:

```powershell
.\scripts\build_msix.ps1 -Output "dist/stemma.msix"
```

Generated `build/`, `dist/`, model, and package artifacts are not committed.

## Version and release workflow

`src/version.py` and `msix/AppxManifest.xml` describe the current branch
build. A release tag still synchronizes both before packaging:

```powershell
.\scripts\sync_release_version.ps1 -Tag v3.2.0
```

Running that command does not publish a release. The GitHub Release is the
authority for what shipped. Follow `store-release-pipeline.md` for tag,
artifact, checksum, and Store submission details. A successful release also
redeploys the website from the new tag's Store listing and screenshots; see
`website.md`.

Before tagging, run the fast suite locally on `main`: merges are not tested
again on GitHub, and a failure would otherwise show only after the tag is
pushed.

Before tagging, refresh the YouTube pieces of the release lock (step 1 of
"Keeping YouTube import working").

## Contribution workflow

1. Start from an issue and add it to
   [GitHub Project 2](https://github.com/users/cyanidesayonara/projects/2).
2. Move the item to In Progress while a branch or pull request is active.
3. Work on a feature branch; never push implementation directly to `main`.
4. Use tests first for behavior and regression changes.
5. Run focused tests, Ruff, and the complete fast suite before handoff.
6. Use a conventional commit message.
7. Open a pull request, then have it reviewed independently: the reviewer
   in `.claude/agents/pr-reviewer.md` runs in a fresh context and its own
   worktree, and its report is posted on the PR unedited. Address the
   findings in follow-up commits. Squash-merge once the findings are
   addressed and CI passes; "Going easy on GitHub" in `../AGENTS.md` covers
   drafts, docs-only PRs, and how often to push. Hand to the maintainer only what needs a human:
   a listening or hands-on check, or a product decision.
8. Close issues and move Project items to Done only after the change is
   merged or the issue's acceptance criteria are otherwise satisfied.

Binding coding-agent rules remain in `../AGENTS.md`.
