"""Plot the core experiment results written by run_experiments.py.

Reads <results_dir>/metrics.csv and per_class.csv and writes, to <results_dir>/figures/:
  - robustness_curves.png/.pdf  accuracy vs shift / rotation / scale,
                                baseline vs the matching augmented model
  - per_digit_rotation.png/.pdf per-digit accuracy at the largest bilinear rotation,
                                baseline vs rot_aug

Every point is the mean over seeds; the shaded band is +/- 1 standard deviation.

Usage (from the coursework folder):
  python plot_results.py                          # reads results/core
  python plot_results.py --results-dir outputs/smoke/results
"""

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files only; no window needed
import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)


# ---- Colours and chart styling ----------------------------------------------
# Two fixed series colours: baseline is always blue, the augmented model always
# orange, in every panel, so colour means the same thing everywhere.
BASELINE_COLOR = "#257de0"
AUGMENTED_COLOR = "#f47230"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"  # axis labels, ticks, subtitles
GRID_COLOR = "#e7e7e7"  # recessive hairline grid
AXIS_COLOR = "#c2c2c2"
TRAIN_RANGE_COLOR = "#f2f2f2"  # background band marking the training range

# For each transform: which augmented condition to compare against, which
# metrics.csv column holds the transform's parameter, its identity value (the
# clean image), and the range the augmented model was trained on (see
# build_settings in run_experiments.py).
PANELS = [
    {
        "transform": "shift", "condition": "shift_aug", "column": "dx",
        "identity": 0.0, "train_range": (-2, 2),
        "title": "Horizontal shift", "xlabel": "Shift dx (pixels)",
    },
    {
        "transform": "rotation", "condition": "rot_aug", "column": "angle_deg",
        "identity": 0.0, "train_range": (-15, 15),
        "title": "Rotation", "xlabel": "Angle (degrees)",
    },
    {
        "transform": "scale", "condition": "scale_aug", "column": "scale",
        "identity": 1.0, "train_range": (0.9, 1.1),
        "title": "Scale", "xlabel": "Scale factor",
    },
]

AUG_LABELS = {"shift_aug": "Shift-augmented", "rot_aug": "Rotation-augmented",
              "scale_aug": "Scale-augmented"}


def _style_axes(ax) -> None:
    """Recessive chrome: light grid behind the data, no top/right spines."""
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_COLOR)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.xaxis.label.set_color(TEXT_SECONDARY)
    ax.yaxis.label.set_color(TEXT_SECONDARY)


def _mean_sd(values: list[float]) -> tuple[float, float]:
    """Mean and sample SD; SD is 0 when there is only one seed (e.g. smoke runs)."""
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, sd


def load_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def curve(rows: list[dict], condition: str, transform: str, column: str,
          identity: float) -> tuple[list[float], list[float], list[float]]:
    """(x, mean accuracy, SD) over seeds for one condition and transform.

    The clean view is added at the identity value (dx=0, angle=0, scale=1) so
    each curve passes through the model's clean accuracy.
    """
    by_x: dict[float, list[float]] = defaultdict(list)
    for row in rows:
        if row["condition"] != condition:
            continue
        if row["transform"] == transform:
            by_x[float(row[column])].append(float(row["accuracy_pct"]))
        elif row["transform"] == "clean":
            by_x[identity].append(float(row["accuracy_pct"]))
    xs = sorted(by_x)
    stats = [_mean_sd(by_x[x]) for x in xs]
    return xs, [m for m, _ in stats], [s for _, s in stats]


def plot_robustness_curves(rows: list[dict], out_dir: Path) -> None:
    """One panel per transform: baseline vs the matching augmented model."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, panel in zip(axes, PANELS):
        transform = panel["transform"]
        column = panel["column"]
        # Use the augmented model's test settings for the paired comparison.
        matched_views = {
            (float(row[column]), row["interpolation"])
            for row in rows
            if row["condition"] == panel["condition"] and row["transform"] == transform
        }
        panel_rows = [
            row for row in rows
            if row["transform"] == "clean"
            or (row["transform"] == transform
                and (float(row[column]), row["interpolation"]) in matched_views)
        ]

        # Shade the range the augmented model saw in training, so it's easy to
        # see where the test views go beyond it.
        lo, hi = panel["train_range"]
        ax.axvspan(lo, hi, color=TRAIN_RANGE_COLOR, zorder=0)
        ax.text((lo + hi) / 2, 0.02, "training range", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=8, color=TEXT_SECONDARY)

        series = [
            ("baseline", "Baseline", BASELINE_COLOR),
            (panel["condition"], AUG_LABELS[panel["condition"]], AUGMENTED_COLOR),
        ]
        data_xs: list[float] = []  # every tested x value plotted in this panel
        for condition, label, color in series:
            xs, means, sds = curve(panel_rows, condition, transform, column, panel["identity"])
            if not xs:
                continue  # condition not present in this results file
            data_xs.extend(xs)
            lower = [m - s for m, s in zip(means, sds)]
            upper = [m + s for m, s in zip(means, sds)]
            ax.fill_between(xs, lower, upper, color=color, alpha=0.18, linewidth=0)
            # A white ring around each marker keeps overlapping points readable.
            ax.plot(xs, means, color=color, linewidth=2, marker="o", markersize=6,
                    markeredgecolor="white", markeredgewidth=1.5, label=label)
            # Direct label at the right-hand end, in text colour, so identity
            # never depends on colour alone.
            ax.annotate(label, (xs[-1], means[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8.5,
                        color=TEXT_PRIMARY)

        ax.set_title(panel["title"], loc="left", fontsize=11, color=TEXT_PRIMARY)
        ax.set_xlabel(panel["xlabel"])
        ax.set_ylabel("Test accuracy (%)")
        # Small pad on the left, a wide one on the right for the end labels.
        x_lo, x_hi = min(data_xs + [lo]), max(data_xs + [hi])
        span = x_hi - x_lo
        ax.set_xlim(x_lo - 0.06 * span, x_hi + 0.55 * span)
        # Ticks only at the tested values, and the axis line stops at the data,
        # so the label area on the right doesn't look like untested x values.
        tested = sorted(set(data_xs))
        ax.set_xticks(tested)
        ax.set_xticklabels([f"{x:g}" for x in tested])
        ax.spines["bottom"].set_bounds(x_lo, x_hi)
        _style_axes(ax)

    # No separate legend: every line is named at its right-hand end.
    fig.suptitle("Accuracy under held-out transforms (mean of seeds, band = ±1 SD; "
                 "y-axes differ per panel)",
                 x=0.01, y=0.99, ha="left", fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, out_dir / "robustness_curves")


def plot_per_digit_rotation(per_class: list[dict], out_dir: Path) -> None:
    """Grouped bars: per-digit accuracy at the largest |angle|, both directions pooled."""
    # Pool +angle and -angle and all seeds: one mean per (condition, digit).
    pooled: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in per_class:
        if row["correct_pct"] != "nan":
            pooled[(row["condition"], int(row["digit"]))].append(float(row["correct_pct"]))
    if not pooled:
        print("per_class.csv has no rows; skipping per-digit plot")
        return
    angle = max(abs(float(r["angle_deg"])) for r in per_class)

    fig, ax = plt.subplots(figsize=(9, 4))
    digits = list(range(10))
    width = 0.38
    series = [("baseline", "Baseline", BASELINE_COLOR, -1),
              ("rot_aug", "Rotation-augmented", AUGMENTED_COLOR, 1)]
    for condition, label, color, side in series:
        means = [statistics.mean(pooled[(condition, d)]) if pooled[(condition, d)] else 0
                 for d in digits]
        # Offset each series half a bar either side of the tick; the white edge
        # gives a thin gap between adjacent bars.
        xs = [d + side * width / 2 for d in digits]
        ax.bar(xs, means, width=width, color=color, edgecolor="white", linewidth=1.5,
               label=label)

    ax.set_xticks(digits)
    ax.set_xlabel("True digit")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_SECONDARY, loc="upper right")
    ax.set_title(f"Per-digit accuracy at ±{angle:g}° rotation (mean of seeds and both directions)",
                 loc="left", fontsize=11, color=TEXT_PRIMARY)
    _style_axes(ax)
    fig.tight_layout()
    _save(fig, out_dir / "per_digit_rotation")


def _save(fig, stem: Path) -> None:
    """Save PNG (for viewing) and PDF (vector, for the report)."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=200, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(f"wrote {stem.with_suffix('.png')} and .pdf")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results/core")
    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    out_dir = results_dir / "figures"

    plot_robustness_curves(load_rows(results_dir / "metrics.csv"), out_dir)
    plot_per_digit_rotation(load_rows(results_dir / "per_class.csv"), out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
