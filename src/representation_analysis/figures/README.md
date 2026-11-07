# MIDL 2027 figures: code and the values behind them
*Assembled 6 November 2026.*

Run each script from its own folder, e.g. `cd real_figures && python3 mds3.py`.
Every path is relative. Each script reads only from `data/` and writes its PNGs next to itself.

Requirements: Python 3, numpy, scipy, matplotlib, scikit-learn (tested on 1.9.1), adjustText.

## Status of the values

- **Final, waiting only for the tag-1 hash check:** E21 pixel reference (`e21_pixels_*.json`).
- **Pre-tag:** everything else in `data/`. These are real measurements from earlier runs, but they
  are recomputed at the tag and may shift. `data/midl_results_20261106/MANIFEST.md` lists the
  known defects of each file.
- **Mock:** the autoencoder rung positions in `mds_like_before_mock.png`, and every panel whose title
  says `[mock]` in the paper mock-ups.

## real_figures/ — plots of real values

| image | script | data |
|---|---|---|
| `real_heatmap_pretag.png` | `real.py` | `f2_heatmap.json` (16×16 Procrustes and mutual k-NN, FETAL PLANES) |
| `real_pixel_reference.png` | `real.py` | `e21_pixels_FETAL_PLANES.json`, `_HC18`, `_UCL`, `_AFRICAN_PLANES` |
| `real_pixel_vs_panel.png` | `pix2.py` | `e21_pixels_FETAL_PLANES.json`, `f2_heatmap.json` |
| `real_mds_panel_pretag.png` | `mds.py` | `f2_heatmap.json`. First-order MDS, stress-1 0.32 |
| `real_mds_second_order_pretag.png` | `mds2.py` | `f2_heatmap.json`. Second-order MDS, stress-1 0.080 |
| `mds_like_before_mock.png` | `mds3.py` | `f2_heatmap.json`. Second-order MDS with the 100-draw permutation null of the stress. Rung positions are a mock |

The pretraining objective and domain labels in `mds3.py` (dictionaries `OBJ` and `DOM`) are the ones
recorded in the HPC registry, as reported on 6 November 2026.

## paper_mockups/ — Fig 1 to 5 and appendix A1 to A14

`main.py` builds `MIDL_paper_figures_mockup.pdf` and one PNG per figure. Panels marked `[draft]` use the
pre-tag files in `data/midl_results_20261105/` and `data/figdata_20261105/`. Panels marked `[mock]` use
synthetic values. The appendix pages reuse the PNGs in `visual_menu_mockups/`.

## visual_menu_mockups/ — V1 to V30

`mock.py` builds the 30 visual mock-ups and `MIDL_figure_mockups.pdf`. It reads
`data/figdata_20261105/` where real data existed and draws synthetic values elsewhere.

## data/

- `midl_results_20261106/` — the HPC results bundle of 6 November, unchanged.
- `midl_results_20261105/` — the HPC results bundle of 5 November, unchanged.
- `figdata_20261105/` — the figure-data bundle of 5 November, unchanged.
