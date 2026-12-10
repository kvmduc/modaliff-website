# Modaliff project page

Static project page for *Modaliff: A Unified Token Diffusion Model for Any-to-Any Generation* (AAAI 2027).
Plain HTML/CSS/JavaScript in the style of the Nerfies academic project-page template (centred title block,
rounded link buttons, grey abstract band, "Input Conditions | Generated Results" carousels). No build step, no
server code, no third-party requests: the CSS is written from scratch (no Bulma). Fonts are self-hosted
(Source Serif 4 for headings, Inter for text, JetBrains Mono for code; SIL OFL 1.1, licences in `static/fonts/`).
Equations are prerendered with KaTeX at build time (`tools/render_math.py`), so the page ships only the KaTeX CSS
and fonts (`static/katex/`, MIT licence) and runs no math JavaScript.

## Preview locally

```bash
cd website
python3 -m http.server 8000
# open http://localhost:8000/
```

Opening `index.html` directly from disk will not work, because browsers block `fetch()` of the JSON files over `file://`.

## Layout

```
index.html            page structure and static text (title block, abstract, method, results, BibTeX)
styles/main.css       all styling (light theme, responsive at 375 / 768 / 1440 px)
scripts/main.js       renders example carousels, tables and figures from data/*.json
data/samples.json     public sample data (generated; do not hand-edit)
data/metrics.json     paper Tables 1–8 values, copied verbatim (strings keep printed precision)
data/links.json       public links (currently only the arXiv paper)
assets/figures/       figures cropped from the vector PDF (generated)
assets/images|audio/  converted sample media: WebP / MP3 (generated)
static/fonts/         self-hosted Source Serif 4, Inter, JetBrains Mono (latin subset) with OFL licence files
static/katex/         KaTeX 0.16.11 stylesheet + woff2 fonts for the prerendered equations
tools/                curation + validation scripts (not needed at runtime)
```

## Common edits

* **Paper / Code links**: the hero shows "Paper (arXiv)" (`paper` in `data/links.json`, also written in
  `index.html`) and a greyed-out "Code (soon)" tag. When the repository is public, add `"code": "<url>"` to
  `data/links.json`; the tag then becomes a normal link button (and change the `<span>` in `index.html` to an `<a>`
  for visitors without JavaScript). Model sections were removed at the authors' request.
* **Equations**: edit the `data-tex` attribute of a `<span class="tex">` / `<div class="tex-display">` in
  `index.html`, then run `python3 tools/render_math.py` (needs `pip install mini-racer`; uses
  `tools/vendor/katex-0.16.11.min.js`).
* **Teaser**: the problem/solution figure under the TL;DR is plain HTML/CSS (`.tz` in `index.html` and `main.css`).
  The looping "one token sequence" animation at the top of *How Modaliff works* is an inline SVG animated with CSS
  (`.tza*` keyframes in `main.css`, one 14 s loop; a static frame for `prefers-reduced-motion`). Its markup is written by
  `python3 tools/make_seq_anim.py` between the `seq-anim` markers in `index.html`; edit geometry and step text there.
* **Change which examples are shown**: edit IDs in `tools/selection.json`, then regenerate (below).
  The Qualitative Results section has one pill tab per route; each tab shows the 4 examples listed in
  its `show_ids`, with the baselines that exist for that route. Routes with a paper figure show paper rows:
  T→I, I→T, A→I, A→T use 4 of the 8 appendix-figure rows; (T+A)→I and (T+I)→I take every image cell
  straight from `paper/main.pdf` (`pdf_rows`: page + embedded-image index, read with `pdfimages`; an
  optional `text` overrides the displayed caption, used for the Fig. 2 boat row's short caption);
  (I+A)→T uses the stored outputs in `aligned_ia2t.json`. (T+I)→A shows the stored Table-3 outputs of all
  four methods (copied selectively to `../website_private/gen/remote_t3/`) for test items with complementary
  conditions: the text names the sound in generic terms ("music plays", "an animal grunting") and the image
  identifies the source or scene (`../website_private/gen/candidates_ti2a_compl.json`, `scores_ti2a_compl.json`). T→A and I→A were generated for
  the page (`../website_private/gen/`); their FlowBind / CoDi / OmniFlow outputs were generated on the same
  inputs with each baseline's official repository and checkpoint (`../website_private/gen/baselines/`,
  repos and weights in `ModalRouter/baselines/`, never inside `website/`).
  IDs are joined to the manifests by key. A sample whose files are missing is skipped and reported,
  never paired by position.
* **Wording, method text, configuration, limitations, BibTeX (arXiv @misc entry)**: edit `index.html`.
* **Per-route intros, method labels, tab order**: `ONE2ONE` / `MULTI` at the top of `scripts/main.js`
  (tabs link as `#qual-<task>`, e.g. `#qual-ta2i`).
* **Author homepages**: wrap each name in `<span class="author-block">` with an `<a href>`; keep the
  `Name<sup>N</sup>` text intact (the validator checks author order and affiliation numbers).
* **Numbers**: `data/metrics.json` is checked against the PDF; change it only together with the paper.

## Regenerate media and validate

```bash
cd website
python3 tools/prepare_assets.py      # reads ../ddpm, ../paper, ../../datasets read-only
python3 tools/validate_site.py       # accuracy vs PDF, media integrity, deploy hygiene
```

Requirements: Python 3.9+, Pillow with WebP, `ffmpeg`/`ffprobe`, `pdftoppm`/`pdftotext`/`pdfimages` (poppler).
`prepare_assets.py` rebuilds `assets/` and `data/samples.json` (add `--with-pdf` to also ship a local copy of the paper PDF;
by default the page links to arXiv). It writes provenance,
the missing-file list and the rsync request to `../website_private/`, outside the deployable site.
When previously missing multi-condition media appear, those sections switch from the static paper
figures to interactive example carousels automatically.

## Deploy (only after author approval)

The deployable site is this folder minus `tools/`, `README.md` and `.gitignore`. All URLs are
relative, so it works at a GitHub Pages sub-path (`https://<user>.github.io/<repo>/`).

1. Create a repository whose root is the contents of `website/`.
2. Either enable *Settings → Pages → Deploy from branch* (root folder), or use the prepared workflow in
   `../website_private/deploy/github-pages.yml` (manual trigger; it excludes `tools/`).
3. Run `python3 tools/validate_site.py` before every push.

Do not commit model weights, datasets or raw evaluation dumps; `.gitignore` blocks common formats.
