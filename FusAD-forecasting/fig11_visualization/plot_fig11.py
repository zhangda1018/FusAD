"""Rebuild the ETTh2 figures from inference. No saved curves are inputs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (CONFIGS, COLUMNS, HORIZON, LOOKBACK, ROOT, SHA, SHOW,
                    TEST, TRAIN, VALID, data, load, sha256)

# Embed TrueType text and preserve every line vertex in the vector outputs.
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.linewidth": 0.95,
                     "pdf.fonttype": 42, "path.simplify": False, "axes.unicode_minus": True})


def positive_pulse(raw):
    """First test origin with exactly one positive HULL pulse at shown hour 85.
    Use only each candidate's observed history, without consulting its forecasts.
    """
    k = COLUMNS.index("HULL")
    for origin in range(VALID, TEST - HORIZON + 1):
        history = raw[origin-SHOW:origin, k]
        if np.count_nonzero(history) == 1 and history[85] > 0:
            return origin
    raise ValueError("No matching history")


def score(actual, predicted):
    diff = predicted.astype(np.float64) - actual
    return dict(mse=float(np.mean(diff**2)), mae=float(np.mean(abs(diff))),
                bias=float(diff.mean()))


def draw(folder, stem, channel, truth, curves, scaled, split_panels):
    """Only draw orange where forecast values exist. Both axes use the same limits."""
    tick = "Standardized " + channel if scaled else channel + " (original scale)"
    vals = np.concatenate([truth, *curves.values()])
    lo, hi = vals.min(), vals.max()
    pad = max((hi-lo)*0.1, 1e-3)
    x = np.arange(SHOW + HORIZON)
    for which in ([None] + list(curves) if split_panels else [None]):
        names = [which] if which else list(curves)
        fig, axes = plt.subplots(1, len(names), figsize=(5.6 * len(names), 4.12), squeeze=False)
        fig.subplots_adjust(left=0.08 if len(names)==2 else .155, right=.982, top=.952,
                            bottom=.25, wspace=.21)
        for ax, name in zip(axes.flat, names):
            ax.set_xlim(0, 200)
            ax.set_ylim(lo - pad, hi + pad*2.6)
            ax.set_xticks(np.arange(0, 201, 25))
            ax.tick_params(length=3.2, labelsize=9.4, pad=3)
            ax.axvspan(SHOW-.5, 200, facecolor="#FFF8EB", zorder=-2)
            ax.axvline(SHOW-.5, lw=.85, linestyle=(0, (4, 3)), color="#837E75")
            line, = ax.plot(x, truth, color="#111111", lw=1.35, label="Ground truth")
            pred, = ax.plot(x[SHOW:], curves[name], lw=1.50, color="#E88600", label="Prediction")
            ax.legend(handles=[pred, line], loc="upper left", borderaxespad=.4,
                      frameon=False, fontsize=9.3, handlelength=2.1, handletextpad=.5,
                      ncol=2, columnspacing=1.3)
            ax.text(.975, .944, "Forecast", ha="right", va="center",
                    transform=ax.transAxes, fontsize=9.3, color="#765219")
            ax.set_xlabel("Hour index", labelpad=4)
            if which or name == names[0]:
                ax.set_ylabel(tick, labelpad=5)
            title = name if which else ("(a) FusAD" if name == "FusAD" else "(b) PatchTST")
            ax.text(.5, -.254, title, transform=ax.transAxes, ha="center", va="top",
                    fontsize=15.5, fontfamily="DejaVu Serif")
        dest = folder / (stem + ("_" + which if which else ""))
        fig.savefig(str(dest)+".pdf", metadata={"CreationDate":None, "ModDate":None,
                     "Title":f"ETTh2 {channel}  |  96-hour forecast from a new run"})
        fig.savefig(str(dest)+".png", dpi=300)
        plt.close(fig)


@torch.inference_mode()
def run_case(dataset, models, origin, channel, stem, folder, split_panels=True):
    dates, raw, z, mu, sigma = dataset
    if origin < VALID or origin + HORIZON > TEST:
        raise ValueError("Requested window extends beyond the test split")
    k = COLUMNS.index(channel)
    x = torch.from_numpy(z[origin-LOOKBACK:origin].copy()).unsqueeze(0)
    forecasts = {}
    for name, net in models.items():
        out = net(x.clone().to(next(net.parameters()).device)).cpu().numpy()
        if out.shape != (1, HORIZON, len(COLUMNS)) or not np.isfinite(out).all():
            raise ValueError(f"Invalid output for {name}")
        forecasts[name] = out[0].copy()
    # All ground-truth reads for plotting and scoring follow the two forward calls.
    shown = slice(origin-SHOW, origin+HORIZON)
    truth, raw_truth = z[shown, k], raw[shown, k]
    scaled = {name:values[:, k] for name, values in forecasts.items()}
    units = {name:values.astype(np.float64)*sigma[k]+mu[k] for name, values in scaled.items()}
    np.savez_compressed(folder / f"{stem}.npz",
                        x=x.numpy()[0], y=z[origin:origin+HORIZON],
                        time=dates[origin-LOOKBACK:origin+HORIZON],
                        columns=np.array(COLUMNS), mean=mu, scale=sigma, **forecasts)
    with (folder / f"{stem}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "row", "time", "phase", "channel", "ground_truth_z", "FusAD_z", "PatchTST_z",
                    "ground_truth_raw", "FusAD_raw", "PatchTST_raw"])
        for i, row in enumerate(range(shown.start, shown.stop)):
            h = i - SHOW
            w.writerow([i, row, dates[row], "forecast" if h >= 0 else "history", channel,
                        float(truth[i]), *[float(p[h]) if h >= 0 else "" for p in scaled.values()],
                        raw_truth[i], *[p[h] if h >= 0 else "" for p in units.values()]])
    draw(folder, stem, channel, truth, scaled, True, split_panels)
    draw(folder, stem+"_raw", channel, raw_truth, units, False, False)
    return dict(channel=channel, origin_row=origin, test_index=origin-VALID,
                input_start=str(dates[origin-LOOKBACK]), shown_start=str(dates[origin-SHOW]),
                forecast_start=str(dates[origin]), forecast_end=str(dates[origin+HORIZON-1]),
                standardized={n:score(truth[SHOW:], p) for n,p in scaled.items()},
                original_scale={n:score(raw_truth[SHOW:], p) for n,p in units.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--row", type=int, help="Optional alternative test origin, zero based")
    parser.add_argument("--channel", choices=COLUMNS, help="Optional alternative channel")
    args = parser.parse_args()
    custom = args.row is not None or args.channel is not None
    dataset = data()
    folder = args.out / "custom" if custom else args.out
    folder.mkdir(parents=True, exist_ok=True)
    if custom:
        cases = [(args.row if args.row is not None else VALID, args.channel or "OT", "example")]
    else:
        cases = [(VALID,"OT","fig11"), (positive_pulse(dataset[1]),"HULL","fig11_hull")]
    models = {name: load(name, args.weights, args.device)[0] for name in CONFIGS}
    manifest = dict(data_sha256=SHA, weights_sha256={n:sha256(args.weights / f"{n}.pt") for n in CONFIGS},
                    standardization_fit_rows=[0, TRAIN], ddof=0, columns=COLUMNS,
                    mean=dataset[3].tolist(), scale=dataset[4].tolist(), device=args.device,
                    input_steps=LOOKBACK, displayed_history=SHOW, forecast_steps=HORIZON,
                    torch=str(torch.__version__), numpy=np.__version__, matplotlib=matplotlib.__version__,
                    cases={})
    for row, channel, stem in cases:
        case = run_case(dataset, models, row, channel, stem, folder)
        manifest["cases"][stem] = case
        print(stem, case["forecast_start"], case["standardized"])
    (folder / "figure_metrics.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
