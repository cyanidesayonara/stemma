# Microsoft Store and release pipeline

## What runs automatically today

Pushing a version tag matching `v*` triggers `.github/workflows/release.yml`:

1. **Sync versions** -- `scripts/sync_release_version.ps1` sets `src/version.py` and `msix/AppxManifest.xml` Identity `Version` from the tag (`v3.0.0` becomes app `3.0.0` and MSIX `3.0.0.0`; prerelease tags `vX.Y.Z-(alpha|beta|rc).N` with `N` in `1..99` map to MSIX fourth-part revisions `100+N`, `200+N`, and `300+N`, so `v3.1.0-beta.1` becomes app `3.1.0` and MSIX `3.1.0.201`). Partner Center reserves the fourth MSIX version segment for Store use and requires `.0` on Store submissions, so prerelease MSIX packages are for sideload testing only; because Windows compares all four parts numerically (`3.1.0.201 > 3.1.0.0`), a sideloaded prerelease MSIX must be uninstalled before installing the stable `X.Y.Z.0` MSIX. The repository files describe the current branch build; tag synchronization remains the guard that makes packaged bits match the release tag.
2. **Validate Store listing** -- after dependency install, `scripts/validate_store_release.py` and `scripts/build_store_listing.py --check` run against the synced `src/version.py` (semver from the tag; prerelease suffixes already stripped by sync). Each command's exit code is checked so a failed validation cannot be masked by a later success. The release fails if listing metadata, assets, or generated outputs are invalid or out of date.
3. **Fast tests** -- same pytest slice as CI (`not slow`, `not hardware`).
4. **PyInstaller** -- `dist/stemma/`, then `stemma.exe` code-signed through SignPath when configured (see "Code signing" below), then `stemma.zip` and `stemma.msix`.
5. **GitHub Release** -- attaches `stemma.zip` and `SHA256SUMS.txt` (and, from the Linux job, the AppImage and `SHA256SUMS-linux.txt`). `stemma.msix` is not a release asset: it is the Store upload, unsigned until the Store signs it, so Windows would refuse to install it. The run keeps it as the `stemma-msix` workflow artifact for 90 days, and `partner-center-submit.yml` downloads it from there.

CI (`.github/workflows/ci.yml`) also runs on `v*` tag pushes so a tag-only release still gets a test run.

## Store listing as code

`store/listing.yaml` is the single source of truth for Partner Center copy, feature bullets, and per-version **What's new** text. It also records the live Store product identity (`store.product_id` `9P2W12L8F381`, package family name, public URL). An archival capture of the previously published Store copy lives in `store/live-snapshot-2026-07-31.md`.

- **Edit YAML, not markdown.** Do not hand-edit `docs/store-listing.md`; it is generated output.
- **Regenerate outputs** after YAML changes:

  ```powershell
  python scripts/build_store_listing.py --version X.Y.Z
  ```

  This refreshes `docs/store-listing.md` and `store/product-update.skeleton.json`.

- **Validate before tagging** (same checks as release CI):

  ```powershell
  python scripts/validate_store_release.py --version X.Y.Z
  python scripts/build_store_listing.py --check --version X.Y.Z
  ```

  Add a `whats_new` entry for every release version. Screenshots under `assets/store_listing/screenshots/` must meet Store minimum size (1366x768) and count requirements.

Partner Center submission is automated end to end by
`.github/workflows/partner-center-submit.yml` (manual `workflow_dispatch`)
with the [Microsoft Store CLI](https://learn.microsoft.com/en-us/windows/apps/publish/msstore-dev-cli/overview)
(`msstore`), which supports MSIX products. Modes:

- **`configure`** -- credentials check only (`msstore reconfigure` + `msstore info`)
- **`update_draft`** -- download `stemma.msix` (the `stemma-msix` artifact
  of the tag's Release run, which expires after 90 days; for releases up to
  v3.6.0, the release asset; only for a tag whose GitHub Release exists,
  since the artifact is uploaded before the release is), stage it
  with `msstore publish --noCommit`, then merge listing fields from
  `store/listing.yaml`, stage them with `submission updateMetadata`, and
  verify them via the submission API. A failed upload or metadata update
  fails the run.
- **`update_metadata`** -- the listing only: ensure a pending draft exists
  (creating one from the release MSIX if needed, which fails only when
  neither the workflow artifact nor, for releases through v3.6.0, the
  release asset is available), then stage and verify the listing as above
- **`submit`** -- commit the staged draft (`msstore submission publish`),
  which ingests the package and starts certification
- **`get_draft`** -- print the submission status, then the staged draft
  JSON. Run it after `submit` to follow certification (Certification ->
  Release -> Publishing -> in the Store), with `StatusDetails.Errors` and
  `CertificationReports`.

A release goes in with two runs:

1. Run **`update_draft`** with the release tag. Check the submission JSON in
   the log and the `submission-metadata` artifact (`get_draft` prints the
   draft again).
2. Run **`submit`** with the same tag. It refuses unless a draft is
   pending (`PendingCommit`) and its What's new is for that tag. Expect "Submission Committed with
   status CommitStarted"; within minutes the status becomes Certification.
   Partner Center shows "Update in certification" after a page reload (it
   lags a few minutes).

Translations under `translations:` in `store/listing.yaml` are staged only
for languages the Partner Center product already has. For each one the
draft lacks, `update_draft` and `update_metadata` print a warning in the
run summary ("Translation es-ES not staged: the draft has no es-ES
listing"); the run still passes, since a product with fewer languages is
valid. To ship that translation, add the language in Partner Center, then
rerun `update_metadata`.

**Never press "Submit for certification" in Partner Center for a draft
staged by the workflow.** Until the draft is committed, Partner Center's
page shows it as "Unchanged" (the old package and listing), and its Submit
button submits that old content. Only mode `submit` commits the staged
package and listing.

```powershell
python scripts/build_partner_center_payloads.py --tag v3.2.0
```

Writes `store/payloads/product-update.json` and `store/payloads/metadata-update.json`
(gitignored) for a local look at what the workflow stages. The package entry
names where the MSIX comes from: a `packageUrl` to the release asset up to
v3.6.0, and a `packageArtifact` (the tag's `stemma-msix` Release run
artifact) after it. `msstore` uploads the downloaded file either way.

## Screenshots

The Store screenshot set is generated from the real window, never captured
by hand:

```powershell
python scripts/generate_screenshots.py --song-dir "C:\path\to\separated\song" --title "Title" --artist "Artist"
```

- `--song-dir` is a separated song folder (`vocals.wav`, `drums.wav`, ...,
  2, 4, or 6 stems). Use a song you have the rights to show. Without it the
  script falls back to the generated review fixture, which is for layout
  checks only: its waveforms look too regular for Store art.
- It writes five 1920x1080 PNGs to `assets/store_listing/screenshots/`,
  replacing the old set: two composed shots (headline beside the window)
  and three full-window shots. The shot list, headlines, and captions live
  in `SHOTS` in the script; the plan behind them is issue #146.
- The committed v3.2 set shows "Makes-Shift Salvation" by HoliznaCC0,
  CC0 1.0, from the "Makeshift Salvation" album on the Free Music Archive
  (https://freemusicarchive.org/music/holiznacc0/makeshift-salvation).
  Separate it with the 6-stem model (htdemucs_6s), then regenerate with
  `--title "Makes-Shift Salvation" --artist "HoliznaCC0"` so the set
  stays consistent.
- `captions.txt` in the same folder holds the Partner Center caption for
  each image, in upload order.
- Release validation checks the count (at least five) and minimum size. Upload stays
  manual: in Partner Center, replace the screenshots in file-name order and
  paste each caption.

## Privacy policy

Partner Center holds the privacy policy as pasted text (Properties >
Privacy policy > "Provide privacy policy text"), not as a URL. The text
comes from `docs/privacy-policy-plain.txt`, a plain-text rendering of
`docs/privacy-policy.md`. When the policy changes, update both files and
paste the plain-text version into Partner Center by hand; the listing
automation does not submit it.

## Manual Store upload (fallback)

Download the `stemma-msix` artifact from the tag's Release run (Actions >
Release > the run > Artifacts, or
`gh run download <run-id> --name stemma-msix`) and upload `stemma.msix` in
[Partner Center](https://partner.microsoft.com/dashboard) under your app
submission packages. The artifact is kept for 90 days; after that, ship a new
release (or rebuild the MSIX locally from the tag, see `DEVELOPMENT.md`).
Releases up to v3.6.0 also have `stemma.msix` as a release asset.

## Keeping the upload link private

A staged draft's `FileUploadUrl` is a write-capable Azure blob SAS link:
anyone holding it can replace the package and images Partner Center
ingests at commit. This repository's Actions logs and artifacts are
public, so the workflow never runs `msstore publish`, `submission get`,
or `submission publish` with `--verbose` (msstore then logs the link),
writes submission JSON only to files, and shows it in the log or the
artifact only through `scripts/redact_submission.py`. Keep it that way
when changing the workflow, and if a link ever does reach a log, delete
that run (`gh run delete <id>`) before the link expires, about a day later.

## Partner Center credentials (GitHub Actions)

`partner-center-submit.yml` runs in the `store` GitHub environment, which is restricted to `main` (enforced both by the environment's deployment branch policy and the job `if` condition). Storing these credentials as `store` environment secrets rather than repository secrets prevents workflows on non-`main` branches from accessing production credentials.

Environment secrets (`store` environment) for `partner-center-submit.yml`:

- `PARTNER_CENTER_SELLER_ID`
- `PARTNER_CENTER_PRODUCT_ID`
- `PARTNER_CENTER_TENANT_ID`
- `PARTNER_CENTER_CLIENT_ID`
- `PARTNER_CENTER_CLIENT_SECRET`

Use **mode `configure`** first, then **`update_draft`** with a release tag (for example `v3.2.0`), check the staged draft, then **`submit`**. Do not submit a workflow-staged draft from Partner Center. Manual MSIX upload remains a fallback if automation fails.

**Listing images are staged by `update_draft`:** the screenshots in `assets/store_listing/screenshots/` (in `captions.txt` order) and the tile, box, and poster art in `assets/store_listing/` (regenerate with `scripts/generate_store_listing_assets.py`). `scripts/stage_store_images.py` marks the Store's current images of those types (screenshots, Icon, StoreLogoSquare, StoreLogo9x16) `PendingDelete`, leaves any other type alone, adds these as `PendingUpload`, and builds the upload zip (the MSIX plus the images) that the workflow PUTs to the draft's `FileUploadUrl`; `submit` then ingests the package and images together. msstore's image model has no description field, so screenshot captions are not sent: add them in Partner Center after certification if wanted, as a separate submission made entirely there. **Not automated:** category and age-rating fields. Release CI validates screenshot count and size; MSIX package icons come from the uploaded package itself: `scripts/generate_app_icons.py` renders them (and `assets/icons/stemma.ico`) from the SVG drawings in `assets/icons/` (pixel-placed drawings at 16, 20, 24, 30, 32, and 36 px, and one large drawing), and `scripts/build_msix.ps1` indexes every size in `resources.pri` so Windows picks the right one.

**Limitation:** `msstore publish` (MSIX package upload) is [documented as free-products-only](https://learn.microsoft.com/en-us/windows/apps/publish/msstore-dev-cli/overview). If package upload fails with that error, the fallback is: upload `stemma.msix` manually in Partner Center first (that makes the pending draft), then run `update_metadata` and `submit`. This fallback is untested: package upload has worked so far, and how Partner Center commits a draft made partly in its own UI has not been tried.

Note: [microsoft/store-submission](https://github.com/microsoft/store-submission) targets EXE/MSI (Win32) packaged apps and does not support MSIX; stemma uses `msstore` instead.

## Local version sync (without tagging)

To align repo files with a would-be tag before committing:

```powershell
.\scripts\sync_release_version.ps1 -Tag v3.2.0
```

This updates local build metadata only; it does not publish v3.2.0. Commit
`src/version.py` and `msix/AppxManifest.xml` when the branch build target
changes.

## The Ko-fi tip link and Store policy

Help > About links an optional tip page on Ko-fi
(https://ko-fi.com/santtunykanen). The tip unlocks nothing. Microsoft Store
Policy 10.8.2 (version 7.20) allows voluntary donations in a non-game PC app
through a secure third-party purchase API. It also asks the submission to
declare that in Partner Center. The automated submission does not set this,
so on the first Store submission after v3.7.0, and whenever Partner Center
asks again:

- Under the submission's properties or declarations, note the use of a
  third-party purchase API.
- In Notes for certification, add: "Help > About links an optional tip page
  on Ko-fi, opened in the browser. Payment is taken entirely by Ko-fi, and
  the tip unlocks no content or features."

## itch.io and Winget

`.github/workflows/release.yml` publishes each stable tag (`vX.Y.Z`) to
[itch.io](https://cyanidesayonara.itch.io/stemma) with `butler`:
`dist/stemma.zip` to the `:windows` channel and
`dist/stemma-x86_64.AppImage` to the `:linux` channel. The steps need the
`BUTLER_API_KEY` repository secret and the `ITCH_TARGET` repository variable
(`cyanidesayonara/stemma`; the page form `cyanidesayonara.itch.io/stemma` is
accepted too), and skip cleanly when either is missing. The page text and
art are updated by hand: see [itch-page.md](itch-page.md).

There is no separate Winget package. The Microsoft Store build is already
installable with `winget install 9P2W12L8F381` (the `msstore` source).

## Code signing (SignPath)

`stemma.exe` in `stemma.zip` (GitHub and itch.io) is signed through the
[SignPath Foundation](https://signpath.org/) free open source program once it
is configured; until then the release skips signing with a notice and the exe
ships unsigned (SmartScreen warns). The Store MSIX needs none of this: the
Store signs it.

- SignPath Foundation signs only the project's own binary, so only
  `stemma.exe` goes to SignPath; the bundled Qt, ONNX Runtime, and Python
  DLLs keep their own vendors' signatures (or none).
- The release job uploads `stemma.exe` as a short-lived artifact, the
  `signpath/github-action-submit-signing-request` action submits it and
  waits up to 20 minutes, the job checks `Get-AuthenticodeSignature` is
  `Valid`, puts the signed exe back in `dist/stemma/`, and then runs the
  frozen diagnostics on it. A release-signing request needs a manual approval
  in SignPath while the run waits; an unapproved or failed request fails the
  release rather than shipping unsigned.
- Configuration (repository settings): secret `SIGNPATH_API_TOKEN` and
  variable `SIGNPATH_ORGANIZATION_ID` turn signing on; with only one of
  them set, the release fails rather than shipping unsigned. Optional variables
  `SIGNPATH_PROJECT_SLUG` (default `stemma`), `SIGNPATH_SIGNING_POLICY_SLUG`
  (default `release-signing`), and `SIGNPATH_ARTIFACT_CONFIGURATION_SLUG`
  (default `stemma-exe`) match the names in SignPath. The artifact
  configuration takes a `version` parameter (the job passes the X.Y.Z from
  `src/version.py`) and enforces it, with product name `stemma`, against the
  exe's version resource, which `stemma.spec` writes from `src/version.py`.

## Linux desktop metadata

`packaging/linux/io.github.cyanidesayonara.stemma.desktop` and
`io.github.cyanidesayonara.stemma.metainfo.xml` (AppStream) describe the app
to Linux software centers; the AppImage carries both, and a Flathub package
uses them as they are. Add a `<release>` entry at the top of the metainfo for
every version: `tests/test_linux_packaging.py` fails the release when the
newest entry is not `src/version.py`. Check it with
`appstreamcli validate packaging/linux/io.github.cyanidesayonara.stemma.metainfo.xml`.
