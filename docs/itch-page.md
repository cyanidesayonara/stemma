# The itch.io page

https://cyanidesayonara.itch.io/stemma carries the same release as the
Microsoft Store listing and the website. The release workflow uploads the
builds with `butler` (see
[store-release-pipeline.md](store-release-pipeline.md#itchio-and-winget)),
but itch.io has no API for the page itself, and its Cloudflare check blocks
automated browsers. So the page text and art are generated here and pasted
into itch.io/game/edit by hand.

## Generate the art and text

```powershell
python scripts/generate_itch_art.py
```

It writes to `build/itch-art/` (gitignored):

| File | What it is |
|---|---|
| `cover-630x500.png` | The cover, at itch.io's cover size: the main logo and the tagline |
| `header-960x320.png` | The theme banner: the arpeggio wordmark beside one lane per stem, guitar muted |
| `screenshots/01_mute_and_solo.gif` | The mixer in use: mute the guitar, solo drums and bass, back to the band |
| `screenshots/02_ab_loop_trainer.gif` | An A-B loop over two bars, the Loop Trainer stepping 0.75x, 0.85x, 1.0x |
| `screenshots/03_*.png` to `08_*.png` | The Microsoft Store screenshots, renumbered after the GIFs |
| `short-description.txt`, `description.txt` | The page text, copied from `store/itch/` |

The GIFs render the real window offscreen on the website's CC0 demo song
(`site/demo/makes-shift-salvation/`), so they match the current build. The
stills are copied from `assets/store_listing/screenshots/`, so regenerate
those first (`scripts/generate_screenshots.py`) when the UI has changed.
ffmpeg encodes the GIFs. `--no-gifs` skips them. `--data-dir` (the
throwaway library the GIFs use) must be under `build/`, since the script
deletes it first.

The page text is kept in `store/itch/` and edited there by hand, from
`store/listing.yaml` and `README.md`. The script copies it next to the art:

- `store/itch/short-description.txt`: one line for the short description
  field.
- `store/itch/description.txt`: the page body. English only. Plain,
  specific prose: no emoji, no buzzwords, few dashes.

Check every version number, file name and size in the text against the
release before pasting.

## Checklist for itch.io/game/edit

Work through the edit form top to bottom, then save.

### Basics

- [ ] **Title:** `stemma`
- [ ] **Project URL:** `cyanidesayonara.itch.io/stemma` (unchanged)
- [ ] **Short description or tagline:** paste `short-description.txt`
- [ ] **Classification:** Tools (not Games)
- [ ] **Kind of project:** Downloadable
- [ ] **Release status:** Released
- [ ] **Pricing:** $0 or donate. Set the suggested donation the maintainer
  picks (for example $5). Nobody has to pay; the Store and GitHub builds
  stay free.

### Uploads

- [ ] **Delete** the six PNG files (`01_practice.png` to `06_setlists.png`)
  from the uploads. They show up as downloads, not as screenshots.
- [ ] `stemma-windows.zip` (the `windows` channel; itch.io names butler
  uploads after the project and channel, not after `dist/stemma.zip`): tick **Windows**. Display
  name: `stemma for Windows (portable zip)`.
- [ ] `stemma-x86_64.AppImage` (the `linux` channel): tick **Linux**. Display
  name: `stemma for Linux (AppImage)`.
- [ ] Both show the release version (for example `3.7.0`), set by butler's
  `--userversion`. Leave it alone.

### Details

- [ ] **Description:** paste `description.txt`. Turn the lines under
  FEATURES into a bulleted list with the editor's list button, and the
  FEATURES and DOWNLOAD lines into headings.
- [ ] **Genre:** leave empty (itch.io's genres describe games), or Other if
  the form insists.
- [ ] **Tags** (up to 10): `music`, `audio`, `music-production`,
  `stem-separation`, `guitar`, `bass`, `drums`, `practice`, `karaoke`,
  `open-source`
- [ ] **App store links:** Windows Store,
  `https://apps.microsoft.com/detail/9p2w12l8f381`
- [ ] **Links** (custom links, or in the description):
  - Website: `https://cyanidesayonara.github.io/stemma/`
  - Source code: `https://github.com/cyanidesayonara/stemma`
- [ ] **AI generation disclosure:** unchanged unless the maintainer decides
  otherwise. The new art is rendered by a script from the app's own UI and
  logo.

### Media

- [ ] **Cover image:** upload `cover-630x500.png`.
- [ ] **Screenshots:** upload everything in `screenshots/`. Then drag them
  into file order: the two GIFs first, then `03` to `08`. Remove any old
  screenshot that is not in this set.
- [ ] **Gameplay video or trailer:** none for now.

### Community and visibility

- [ ] **Community:** Comments.
- [ ] **Visibility and access:** Public.

### Metadata tab

- [ ] **Platforms:** Windows, Linux (they also follow the upload labels).
- [ ] **Languages:** English. The app's interface is English only; the
  Spanish and Catalan text exists only for the Store listing and the
  website.
- [ ] **Inputs:** Keyboard, Mouse.
- [ ] **Accessibility:** none of itch.io's options apply. The shortcuts are
  fixed, and the light theme is not a high-contrast mode, so leave them
  unticked rather than overclaim.

### Theme (Edit theme, on the page itself)

stemma's dark palette, from `src/ui/styles.py` (the same values as
`site/palette.css`; `#11111b` is `ON_ACCENT` there). The field names are
the ones in itch.io's theme editor:

| Theme field | Value | App name or note |
|---|---|---|
| BG | `#11111b` | on-accent, the Store screenshots' backdrop |
| BG 2 | `#1e1e2e` | base |
| Text | `#cdd6f4` | text |
| Link | `#4fb8b8` | accent (teal) |
| Headers (More options) | empty, so headings use the text colour | |
| Buttons (More options) | `#4fb8b8` | accent |
| BG2 Alpha | full | |
| Font | Lato, size Large | close to Segoe UI |
| Screenshots | Auto | |

itch.io has no setting for the button text or border colours. It picks
them itself from the colours above (white button text on the live page).

- [ ] **Banner:** upload `header-960x320.png` under Images, Align: Center.
- [ ] **Background:** none.
- [ ] Save the theme, reload the public page, and check it as a logged-out
  visitor.

## After a release

The builds update themselves through butler. Regenerate the art and revisit
this checklist only when the Store screenshots or listing text change.
