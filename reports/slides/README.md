# Demo deck

A slide deck that presents the repository: the workflow (seed sampler, predictor, estimator,
and the history they learn from), the result cache, and the results of the history experiment.
It is written in [Quarto](https://quarto.org/) (reveal.js) and served by a small Express server.

## Running it

Needs Quarto (tested with 1.11) and Node.js 18 or newer. From this folder:

```sh
npm install        # Express, plus local copies of d3 and Observable Plot (scripts/vendor.mjs)
npm run serve      # quarto render, then http://127.0.0.1:3000/
```

| Command | What it does |
|---|---|
| `npm run render` | `quarto render`: writes the deck to `_site/` |
| `npm start` | serves `_site/` as last rendered. `PORT` and `HOST` change the address; `HOST=0.0.0.0` makes it reachable from other machines |
| `npm run serve` | both of the above |
| `npm run preview` | `quarto preview`: rebuilds and reloads on every save, while editing |
| `npm run data` | rebuilds `data/slides_data.js` from the results (below). Needs the repository's Python environment and the result cache |
| `npm run export` | a PDF and a single self-contained HTML file to send to someone (below) |

## Sending it to someone

```sh
npm run export     # writes export/efficient-evals-slides.html and export/efficient-evals-slides.pdf
```

Both files stop before the appendix: they end with the three results slides. The served deck
keeps the appendix. In `index.qmd`, the appendix and the one sentence that points to it are
marked `{.content-hidden when-meta="without-appendix"}`, and the export renders with
`without-appendix: true`. Anything else that should be left out of the shared version gets the
same mark.

- **`efficient-evals-slides.pdf`** (about 0.4 MB, 15 pages): one page per slide. It opens
  anywhere and is the safe choice for email. The charts are static, and the Table buttons and
  the "hover" and "switch" hints are left out.
- **`efficient-evals-slides.html`** (about 4.6 MB): the deck in one file, with every
  script, style and number inside. Double-click it to open it in any browser. It needs no
  server and no network, and the charts stay interactive. Some mail systems block `.html`
  attachments, so a shared drive or a zip works better.

The script renders the single file with Quarto (`embed-resources`) into a scratch folder, so
`_site/` is left alone. It then prints that file with headless Chrome (or Edge, or Chromium;
`CHROME=/path` picks one) and checks that every chart drew. `export/` is not committed:
rerun the command after changing the slides. For a PDF by hand, open `/pdf` (reveal.js
print layout) and print from the browser with background graphics on.

Keys during the talk: `s` speaker notes, `f` full screen, `o` overview, `Esc` the slide menu.
Each chart has a **Table** button that shows the same numbers as a table, and its dots show
their values on hover. On the "Results at a glance" slide, the buttons switch the history.

## Where the numbers come from

The deck never computes a result and contains no number typed into a chart. `build_data.py`
gathers everything into `data/slides_data.js`:

- the four summaries of the history experiment, `reports/models_run_here_<arm>.csv`, read
  with the same code as `reports/analysis.html` (`scripts/build_analysis.py`);
- from the result cache: the 29 models of the experiment and their full scores, the borrowed
  history's full scores, and a few facts about the cache;
- the ranking study of the own history, `reports/ranking_own.csv` and
  `reports/ranking_own_gaps.csv` (`scripts/build_ranking.py`). The two ranking figures are
  sections 3 and 4 of `reports/ranking.html`, with that page's default methods and colours.

`data/slides_data.js` is committed, so the deck can be rendered without the cache. It is a
JavaScript file (`window.SLIDE_DATA = ...`) rather than JSON, so the deck also works when
`_site/index.html` is opened straight from disk. Express serves `data/` from this folder, not
from the rendered copy, so after `npm run data` a browser reload is enough.

The numbers written in the slides' text were checked against the same files, and the
"364 of 378" comparison was recomputed from them. If they change, check the text.

The deck: the pieces (workflow, history, seed samplers, predictors, estimators, seed plus a
random sample, caching), what was run, four results slides (the two ranking figures, the second
at 30 and at 100 items, and the IRT-anchor table), then an appendix: the design of the
experiment, the earlier results slides of the history experiment, and how to reproduce.

## Files

| File | Role |
|---|---|
| `index.qmd` | the slides |
| `theme.scss` | colours (the validated palette of `reports/analysis.html`), type, cards, tiles, diagrams |
| `assets/charts.js` | every chart and generated diagram, keyed by name |
| `assets/header.html` | loads the local libraries, the data and `charts.js` |
| `build_data.py` | writes `data/slides_data.js` |
| `server.js` | the Express server |
| `scripts/vendor.mjs` | copies d3 and Plot into `assets/vendor/` after `npm install` |
| `scripts/export.mjs` | `npm run export`: the single HTML file and the PDF, in `export/` |
| `_quarto.yml` | renders `index.qmd` only, into `_site/`, with `assets/` and `data/` copied beside it |

`node_modules/`, `_site/` and `assets/vendor/` are not committed.

## Adding a chart

1. If it needs numbers that are not in `data/slides_data.js` yet, add them in `build_data.py`
   and run `npm run data`. Most result charts need nothing new: every row of the four summaries
   is there.
2. Add a function to `CHARTS` in `assets/charts.js`. It gets the element and its size, reads
   the rows with `find({...})`, and returns `{figure, legend, table}`. The table is what the
   Table button shows.
3. Put `<div class="chart" data-chart="your-name" data-width="1150" data-height="260"></div>`
   in a slide, inside a ```` ```{=html} ```` block.

Rules the deck keeps, as the analysis report does: no network at all (the libraries are local
copies), one benchmark per figure and nothing pooled across benchmarks, colour fixed per history
(borrowed orange, own blue, mixed aqua) on the history slides, and a legend or labels on every
chart. The ranking figures keep `reports/ranking.html`'s colours for their four methods.

Card headings use `[Title]{.card-title}`, not `####`: pandoc turns a div that starts with a
heading into a `<section>`, which reveal.js then counts as a slide.
