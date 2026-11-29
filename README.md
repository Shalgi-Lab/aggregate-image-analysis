# Protein aggregate classification

Code for the aggregate analysis in *Suppression of FUS aggregation by proteasome
inhibitors* (Nature Communications). It segments nuclei, detects
protein aggregates and classifies each cell as AGG+, AGG- or GFP-.

## System requirements

- Windows 11 Pro, Python 3.10 (tested configuration)
- Package versions are listed in `requirements.txt`
- An NVIDIA GPU is recommended (tested on an RTX 3060, 12 GB). Use `--cpu` to run without one.

## Installation

    pip install -r requirements.txt

For GPU use, install the PyTorch build matching your CUDA version first (tested with
PyTorch 2.7.1, CUDA 11.8). Cellpose downloads its model weights on first use.

## Demo

`demo/` contains one example field of HTT-polyQ-GFP cells (DMSO control).

    python aggregate_analysis.py demo/nuclei.tif demo/protein.tif --out cells.csv

This prints `AGG+: 6, AGG-: 35, GFP-: 77` and saves `cells.csv` and the AGG detection
QC image `cells_agg_decision.png`. Expected outputs are `demo/expected_cells.csv` and
`demo/expected_cells_agg_decision.png`.
Typical run time is under a minute on the tested GPU.

## Running on your data

    python aggregate_analysis.py NUCLEI.tif PROTEIN.tif --out cells.csv

Input: two 16-bit grayscale TIFF images of the same field, nuclei and aggregating protein, each
a 2D image or a Z-stack. Export the raw data without rescaling, binning or 8-bit/RGB conversion.
Expression thresholds are raw intensities and depend on the microscope settings, so they must be
set again for other data. Set the pixel size and expression cutoff in `config.json`. Cutoffs used in the paper:

| Construct | `expression_region` | `expression_threshold` |
|---|---|---|
| FUS | `nucleus` | 1000 |
| HTT, TDP-43 | `cytoplasm` | 200 |

Output:
- `cells.csv`: aggregate count, diffuse protein intensity and phenotype of every cell
- `cells_agg_decision.png` (named after `--out`): AGG detection QC, the protein image (gamma 0.5) with nuclei (blue, numbered as in
  `cells.csv`), detected aggregates (green) and candidates rejected by size (yellow: too small,
  brown: too large)

## Method

1. Maximum-intensity projection.
2. Aggregates: Gaussian smoothing (sigma 1 px), background subtraction (Gaussian, sigma 20 px),
   Otsu threshold, dilation, hole filling, area filter.
3. Nuclei: Cellpose. Small objects and nuclei covered at least 98% by aggregate are removed.
4. Each aggregate is assigned to its nearest nucleus.
5. Diffuse intensity: mean protein signal outside aggregates, in the nucleus or in a
   perinuclear ring (`cytoplasm`).
6. AGG+: at least one aggregate. AGG-: no aggregate, diffuse intensity above threshold.
   GFP-: no aggregate, diffuse intensity at or below threshold.

Aggregate size limits are set in `config.json` in pixels (21-777 px = 2.2-80 um2 at 0.32 um
pixels). Other settings are fixed in the script and were tuned for 0.32 um pixels.
