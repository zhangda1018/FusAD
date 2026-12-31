# ETTh2 Forecast Visualization

`plot_fig11.py` compares FusAD and PatchTST forecasts on the ETTh2 dataset. It loads the saved model weights, runs inference on fixed test windows, and exports the figures and the values plotted at each time step. It does not retrain either model.

## Directory structure

```text
./
├── plot_fig11.py          # Runs inference and generates the plots
├── common.py              # Handles data preparation and model loading
├── data/ETTh2.csv         # ETTh2 data used in the examples
├── models/                # FusAD and PatchTST model implementations
├── weights/               # Pretrained weights for both forecasting models
└── requirements.txt       # NumPy, Matplotlib, and einops
```

## Install dependencies

We recommend Python 3.8 or later. Install the plotting dependencies from the directory containing `plot_fig11.py`.

```bash
pip install -r requirements.txt
```

The script also requires PyTorch 2.0 or later. For CPU inference, install PyTorch with the following command.

```bash
pip install torch
```

For GPU inference, follow the [PyTorch installation instructions](https://pytorch.org/get-started/locally/) and select the command for your CUDA version.

## Generate the figures

### CPU

```bash
python plot_fig11.py --device cpu
```

### CUDA-enabled GPU

```bash
python plot_fig11.py --device cuda
```

## Output files

By default, the script writes the following files to `results/`.

| File | Contents |
| --- | --- |
| `fig11.png`, `fig11.pdf` | Two panels comparing each model's forecast with the observed `OT` values on the standardized scale. |
| `fig11_raw.png`, `fig11_raw.pdf` | The same comparison in the original units of `OT`. |
| `fig11.csv` | Timestamps, observed values, and both models' forecasts for the plotted channel on the standardized and original scales. |
| `fig11.npz` | Model inputs, ground truth, forecasts, timestamps, channel names, and standardization parameters for all seven channels. |
| `figure_metrics.json` | Window details, weight checksums, configuration settings, and accuracy metrics for each forecast window. |
| `fig11_hull.*` | Supplementary plots and data for the `HULL` channel. |

## Choose a forecast window and channel

Use `--row` to specify the first row to forecast and `--channel` to select the channel to plot. The entire forecast window must fall within the test set.

```bash
python plot_fig11.py --row 11520 --channel OT --device cpu
```

If you specify either option, the script writes the results to `results/custom/` by default.

## Forecasting and plotting settings

- **Data.** The script reads all seven channels from `data/ETTh2.csv` in the order they appear in the CSV file.
- **Standardization.** For each channel, the script computes the mean and population standard deviation using only rows `0:8640` (rows 0 through 8639).
- **Forecast window.** Each model uses 336 hourly observations to forecast the next 96 hours.
- **Displayed history.** Each plot shows the last 104 hours of observations before the forecast begins.
- **Main figure.** The forecast for the `OT` channel starts at row `11520`, the first forecast origin in the test set.
- **Model weights.** The script loads `weights/FusAD.pt` and `weights/PatchTST.pt`.

Row numbers start at zero and exclude the CSV header.
