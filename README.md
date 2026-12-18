# COMP0090-Group-Coursework

UCL COMP0090 group investigation into when convolution preserves translation equivariance, how pooling affects it, and how data augmentation changes a CNN's robustness to translation, rotation, and scaling on MNIST.

## Setup

Use 64-bit Python 3.11. Run these commands in PowerShell from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "from torchvision.datasets import MNIST; print(len(MNIST('data', train=True, download=True)), len(MNIST('data', train=False)))"
```

The last command prepares `data/MNIST/raw/` and prints `60000 10000` for the official training and test sets. To use an existing copy, place the four unpacked IDX files with their standard hyphenated names in that folder before running the command.

On Linux or Apple silicon macOS, create the environment with `python3.11 -m venv .venv` and use `./.venv/bin/python` in the remaining commands. On macOS, omit `--index-url https://download.pytorch.org/whl/cpu`.

For the figures notebook and `plot_results.py`, run `.\.venv\Scripts\python.exe -m pip install -r requirements-analysis.txt` on Windows or use `./.venv/bin/python` on Linux or macOS. Select the virtual environment as the notebook kernel in VS Code.

## Experiment design

| Training condition | Test images |
| --- | --- |
| No augmentation | Shifted digits |
| No augmentation | Rotated and resized digits, evaluated separately |
| Shift augmentation | Shifted digits |
| Rotation and scale augmentation | Rotated and resized digits, evaluated separately |

Evaluate each trained model on clean test images as well. Reuse the unaugmented model for both transformed evaluations within each seed. Hold the CNN architecture, data split, optimiser, and training budget fixed across training conditions. Select checkpoints using validation data and evaluate on the same held-out images for every condition.

Record clean and transformed top-1 accuracy, their difference in percentage points, and prediction agreement for paired images. Use at least five seeds and report mean and standard deviation alongside paired augmentation comparisons. Use the analytic checks to assess convolution equivariance, boundary effects, and global versus local pooling. Use the rotation and scaling evaluations to check the effects of angle, interpolation, and augmentation range.

## Repository layout

| Path | Purpose |
| --- | --- |
| `data.py` | Load MNIST and define the training, validation, and test splits. |
| `transforms.py` | Share translation, rotation, and scaling between augmentation and evaluation. |
| `model.py` | Define the small grayscale CNN and expose feature maps. |
| `train.py` | Train a model and select a checkpoint using validation data. |
| `evaluate.py` | Measure top-1 accuracy, accuracy drop, and clean/transformed prediction agreement. |
| `run_experiments.py` | Run the core comparisons across training conditions and seeds. |
| `plot_results.py` | Plot saved metrics into the report figures (`robustness_curves`, `per_digit_rotation`). |
| `experiments/` | Run the angle sweep, grid-preserving and interpolated rotation comparisons, and augmentation-range checks. |
| `tests/` | Check convolution, boundary behaviour, pooling, transforms, and reproducibility. |
| `docs/` | Write-ups on the transforms, MNIST/CNN setup, and translation checks. |
| `results/` | Store per-run metrics and small report tables. |
| `notebooks/figures.ipynb` | Summarise saved metrics and build report figures. |

Keep datasets and large generated outputs in the ignored `data/` and `outputs/` folders. Trained checkpoints are committed under `checkpoints/` for reproducibility.
