"""Per-cell protein aggregate classification (AGG+ / AGG- / GFP-).

Usage: python aggregate_analysis.py NUCLEI.tif PROTEIN.tif --out cells.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import distance_transform_edt
from skimage.filters import gaussian, threshold_otsu
from skimage.measure import label, regionprops, regionprops_table
from skimage.morphology import dilation, disk, remove_small_holes
from skimage.segmentation import find_boundaries, relabel_sequential

SIGMA_SMALL_PX = 1
SIGMA_LARGE_PX = 20
DILATION_UM = 0.5
HOLE_FILL = 200
MIN_NUCLEUS = 80
MAX_AGGREGATE_OVERLAP = 0.98
RING_GAP_UM = 0.5
RING_WIDTH_UM = 2.75


def load_image(path):
    """Read a 2D image, or a Z-stack as its maximum-intensity projection."""
    image = np.squeeze(tifffile.imread(path))
    if image.ndim == 3:
        image = image.max(axis=0)
    if image.ndim != 2:
        raise ValueError(f"{path}: expected one grayscale image or Z-stack")
    if image.dtype != np.uint16:
        raise ValueError(f"{path}: expected a 16-bit image, got {image.dtype}")
    return image


def detect_aggregates(protein, cfg):
    """Difference-of-Gaussians background subtraction, Otsu threshold, size filter."""
    scale = cfg["pixel_size_um"]
    smooth = gaussian(protein, sigma=SIGMA_SMALL_PX)
    background = gaussian(smooth, sigma=SIGMA_LARGE_PX)
    foreground = np.clip(smooth - background, 0, None)

    mask = foreground > threshold_otsu(foreground)
    mask = dilation(mask, disk(max(1, int(round(DILATION_UM / scale)))))
    mask = remove_small_holes(mask, area_threshold=int(HOLE_FILL / scale))

    objects = label(mask)
    props = regionprops_table(objects, properties=["label", "area"])
    keep = props["label"][
        (props["area"] >= cfg["min_aggregate_px"])
        & (props["area"] <= cfg["max_aggregate_px"])
    ]
    return np.isin(objects, keep), objects


def segment_nuclei(nuclear, aggregates, model, cfg):
    """Cellpose segmentation; drops debris and aggregates mis-segmented as nuclei."""
    nuclei = model.eval(nuclear.astype(np.float32))[0].astype(np.int32)
    keep = [
        p.label for p in regionprops(nuclei, intensity_image=aggregates.astype(np.uint8))
        if p.area >= MIN_NUCLEUS / cfg["pixel_size_um"]
        and p.image_intensity.sum() / p.area < MAX_AGGREGATE_OVERLAP
    ]
    return relabel_sequential(nuclei * np.isin(nuclei, keep))[0]


def nearest_nucleus(nuclei):
    """Label every pixel with its nearest nucleus."""
    index = distance_transform_edt(nuclei == 0, return_distances=False, return_indices=True)
    return nuclei[tuple(index)]


def pseudo_cytoplasm(nuclei, nearest, cfg):
    """Perinuclear ring, split between neighbouring cells."""
    inner = RING_GAP_UM / cfg["pixel_size_um"]
    outer = inner + RING_WIDTH_UM / cfg["pixel_size_um"]
    binary = nuclei > 0
    ring = dilation(binary, disk(outer)) & ~dilation(binary, disk(inner))
    return np.where(ring, nearest, 0)


def diffuse_intensity(region, protein, aggregates, n_cells):
    """Mean protein intensity per cell, excluding aggregate pixels."""
    flat = region.ravel()
    outside = (~aggregates).ravel()
    values = protein.ravel().astype(float)

    def mean(select):
        weight = select.astype(float)
        count = np.bincount(flat, weights=weight, minlength=n_cells + 1)
        total = np.bincount(flat, weights=values * weight, minlength=n_cells + 1)
        return np.divide(total, count, out=np.zeros_like(total), where=count > 0), count

    diffuse, count = mean(outside)
    whole, _ = mean(np.ones_like(outside))
    return np.where(count > 0, diffuse, whole)[1:]


def analyze_field(nuclear, protein, model, cfg):
    aggregates, candidates = detect_aggregates(protein, cfg)
    nuclei = segment_nuclei(nuclear, aggregates, model, cfg)
    cells = classify_cells(nuclei, protein, aggregates, cfg)
    return cells, nuclei, aggregates, candidates


def classify_cells(nuclei, protein, aggregates, cfg):
    n_cells = int(nuclei.max())
    columns = ["cell", "n_aggregates", "diffuse_intensity", "phenotype"]
    if n_cells == 0:
        return pd.DataFrame(columns=columns)

    nearest = nearest_nucleus(nuclei)
    counts = np.zeros(n_cells + 1, dtype=int)
    for obj in regionprops(label(aggregates)):
        owners = nearest[obj.coords[:, 0], obj.coords[:, 1]]
        counts[np.bincount(owners).argmax()] += 1

    if cfg["expression_region"] == "nucleus":
        region = nuclei
    elif cfg["expression_region"] == "cytoplasm":
        region = pseudo_cytoplasm(nuclei, nearest, cfg)
    else:
        raise ValueError('expression_region must be "nucleus" or "cytoplasm"')
    intensity = diffuse_intensity(region, protein, aggregates, n_cells)

    phenotype = np.where(counts[1:] > 0, "AGG+",
                         np.where(intensity > cfg["expression_threshold"], "AGG-", "GFP-"))
    return pd.DataFrame(dict(zip(
        columns, (np.arange(1, n_cells + 1), counts[1:], intensity, phenotype))))


def save_qc(path, protein, nuclei, aggregates, candidates, cfg):
    """Protein channel with nuclei, detected aggregates and rejected candidates outlined."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    lo, hi = np.percentile(protein, (1, 99.9))
    shown = np.clip((protein - lo) / max(hi - lo, 1), 0, 1) ** 0.5
    rgb = np.repeat(shown[..., None], 3, axis=2)

    area = np.bincount(candidates.ravel())
    small = np.where((area < cfg["min_aggregate_px"])[candidates], candidates, 0)
    large = np.where((area > cfg["max_aggregate_px"])[candidates], candidates, 0)
    grown = dilation(aggregates, disk(max(1, int(round(0.5 / cfg["pixel_size_um"])))))
    layers = [
        ("Nuclei", (0.45, 0.75, 1.0), nuclei),
        ("Rejected - too small", (1.0, 1.0, 0.0), small),
        ("Rejected - too large", (0.55, 0.27, 0.07), large),
        ("Detected aggregate", (0.0, 0.85, 0.1), label(grown)),
    ]
    for _, color, objects in layers:
        rgb[dilation(find_boundaries(objects, mode="inner"), disk(1))] = color

    height, width = protein.shape
    fig = plt.figure(figsize=(width / 100, height / 100 + 0.4), dpi=100)
    ax = fig.add_axes([0, 0, 1, height / (height + 40)])
    ax.imshow(rgb, interpolation="nearest")
    ax.axis("off")
    fig.suptitle("AGG Detection Decision", y=0.995, va="top", fontsize=14)
    for p in regionprops(nuclei):
        y, x = p.centroid
        ax.text(x, y, str(p.label), color=layers[0][1], fontsize=6, ha="center", va="center")
    ax.legend(handles=[Line2D([], [], color=c, linewidth=3, label=n) for n, c, o in layers if o.any()],
              loc="lower right", fontsize=8, facecolor="black", labelcolor="white")
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("nuclei", help="nuclear stain image (TIFF)")
    parser.add_argument("protein", help="aggregating protein image (TIFF)")
    parser.add_argument("--config", default=Path(__file__).resolve().parent / "config.json")
    parser.add_argument("--out", default="cells.csv")
    parser.add_argument("--cpu", action="store_true", help="run Cellpose without a GPU")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    nuclear, protein = load_image(args.nuclei), load_image(args.protein)
    if nuclear.shape != protein.shape:
        parser.error("the two images must have the same size")

    from cellpose import models
    model = models.CellposeModel(gpu=not args.cpu)
    cells, nuclei, aggregates, candidates = analyze_field(nuclear, protein, model, cfg)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out, index=False, float_format="%.2f")
    save_qc(out.with_name(out.stem + "_agg_decision.png"), protein, nuclei, aggregates, candidates, cfg)
    print(", ".join(f"{p}: {(cells['phenotype'] == p).sum()}" for p in ("AGG+", "AGG-", "GFP-")))


if __name__ == "__main__":
    main()
