# CNN Translation Equivariance and Invariance Implementation Plan

> For agentic workers implementing this plan in a later turn, use the Superpowers executing-plans or subagent-driven-development skill. The checkboxes record implementation and verification steps.

**Goal** — Explain when a convolution follows an input shift, show how fixed-stride pooling changes that behaviour, and measure how training augmentation affects predictions on shifted, rotated, and resized MNIST digits.

**Architecture** — Use one fixed CNN and four training conditions: `baseline`, `shift_aug`, `rot_aug`, and `scale_aug`. Keep the mathematical checks independent of training. Train a checkpoint once per condition and seed. One runner evaluates unique held-out views, including any selected extension views. One plotting command reads the saved metrics and generates the report figures.

**Environment** — Python 3.11, the existing CPU PyTorch 2.8 and Torchvision 0.23 environment, standard-library `unittest` and `csv`, and the existing optional Matplotlib notebook dependencies. Run the commands below from the repository root with the virtual environment's Python.

**Specification** — [COMP0090 assessment brief](<../../../../COMP0090_Group_Activity_Assessment.pdf>) and [group coursework plan](<../../../../Intro to DL - CNNs Coursework Plan.pdf>). The brief assesses how well the evidence supports the claim, the controls and limits of the analysis, and whether the work is reproducible. The group plan supplies the four core comparisons and extension questions.

## Experiment design

The claim to investigate has two parts. A stride-1 convolution with shared weights is translation-equivariant for integer shifts on a circular grid, or in valid interior regions where the boundary agrees. A classifier built from convolution, strided pooling, and a location-dependent head can change its prediction after a shift. Rotation and scaling pose separate questions about the learned classifier. Translation equivariance alone supplies no guarantee about either transformation.

| Training condition | Augmentation during training | Held-out evaluation |
| --- | --- | --- |
| `baseline` | Identity | Clean, translations, rotations, and scaling |
| `shift_aug` | Uniform independent integer shifts in `[-2, 2]` pixels in each direction | Clean and translations |
| `rot_aug` | One centred rotation per image. Angle uniform in `[-15°, +15°]` and scale fixed at `1.0` | Clean and rotations |
| `scale_aug` | One centred scale change per image. Scale uniform in `[0.90, 1.10]` and angle fixed at `0°` | Clean and scaling |

These four training conditions compare the baseline with shift, rotation, and scaling augmentation separately. Use the same baseline checkpoint for the corresponding transformed comparisons within each seed.

- **Model and training defaults.** Two stride-1 convolution and stride-2 max pooling blocks, a linear 10-class head, cross-entropy, Adam at `0.001`, batch size `128`, and `8` epochs. Treat these as initial engineering choices. Check feasibility on the validation split, then freeze the settings before the final test runs.
- **Splits and seeds.** Reserve `5,000` of the official training images for clean validation. Use one fixed permutation with split seed `2026` and train on the other `55,000` images. Use the official `10,000` held-out test images for final evaluation. Use training seeds `11, 22, 33, 44, 55`. Within each seed, hold initial weights and training sample order constant across conditions.
- **Primary test views.** Use signed horizontal offsets `±1, ±2, ±3, ±4` pixels, angles `±15°, ±30°, ±45°`, and scales `0.80, 0.90, 1.10, 1.20`. Apply one transformation at a time. Preserve the `28×28` canvas, fix its centre, and fill newly exposed pixels with background zero. Use bilinear interpolation for the primary rotation and scaling views. Integer translation uses exact pixel copying.
- **Primary measures.** For each seed and view, calculate accuracy from the number of correct predictions divided by the number of images. Accuracy drop is clean accuracy minus transformed accuracy in percentage points. Prediction agreement is the percentage of images whose top-1 prediction matches their clean prediction. Pair by original image ID and compare augmentation conditions using per-seed differences on the same view. Report means, sample standard deviations, and the five paired differences for the main comparisons.
- **Interpretation.** The pooling example isolates a mechanism. The trained CNN experiment measures its behaviour together with padding and its classifier head. A difference between one- and two-pixel shifts is a hypothesis to test. Rotation accuracy may reflect angle, interpolation, clipping, and ambiguous labels. A quarter-turn preserves the sampling grid and can still change what a filter detects. Improvement on out-of-range examples is possible.

### What to take from the supplied sources

| Source | What to carry into the implementation |
| --- | --- |
| [Module TiA 3, Inductive Bias and Equivariance](<../../../../COMP0090/tia_03_inductive_bias/activity.ipynb>) | Adapt the two-order feature comparison in cells 6–7. Use the circular shift specifically for the controlled test. Add a separate zero-boundary counterexample and the local pooling test. The synthetic two-class CNN is a reference for that diagnostic. |
| [Module TiA 2, Generalisation](<../../../../COMP0090/tia_02_generalisation/activity.py>) | Adapt the comparison in `shift_experiment` that evaluates the same fitted model on clean and rotated held-out samples. Retain the same-example comparison and use the project's MNIST CNN and shared transforms. |
| [Module TiA 4, Self-Supervised Representations](<../../../../COMP0090/tia_04_self_supervision/activity.ipynb>) | Use its example of augmentation changing a label-relevant feature to justify moderate training ranges and the large-angle class breakdown. |
| [PracticalCNN.ipynb](<../../../../PracticalCNN.ipynb>) | Adapt the separate transforms and loaders in cells 21–26 and the validation-based checkpoint selection and held-out evaluation in cells 35–42. Build a small grayscale CNN for this dataset. |
| [training_utils.py](<../../../../training_utils.py>) | Adapt the batch loop in `train` and evaluation mode and prediction collection in `validate`. Use MNIST batches with IDs, seed inside each run, and weight loss and accuracy by image count so a short final batch contributes correctly. |
| [dataset.py](<../../../../dataset.py>) | Reuse the idea of applying a transform as each item is loaded. Use Torchvision's MNIST reader for IDX data. The practical's custom loader takes camera-trap paths, RGB images, and species labels. |
| [Interactive explainer](<../../../../Equivariance vs Invariance — Interactive Explainer.html>) | Use its wrap versus zero-boundary comparison and its global versus local pooling examples to check the toy test design. Use numerical results generated by this project in the report. |
| [LeCun et al., early digit CNN](<../../../../Handwritten Digit Recognition with a Back-Propagation Network.pdf>), [LeCun et al., LeNet-5](<../../../../paper.pdf>), [Cohen and Welling](../../../../cohenc16.pdf), [Zhang](<../../../../Making Convolutional Networks Shift-Invariant Again.pdf>) | Use LeCun for shared weights and early recognition architecture, Cohen and Welling for the distinction between translation and rotation equivariance, and Zhang for the downsampling and prediction consistency tests. The group's [research overview](../../../../COMP0090_CNN_Research_Overview.pdf) supplies expectations to test. |

Reference the original module or practical in a short code comment and the README wherever you directly adapt a snippet. These materials give patterns for the core implementation. A reproduced figure or statistic should be traceable to this project's tests or saved run data.

## Implementation standards

Keep the current flat layout. Write small, typed functions for transforms, scoring, and selecting test views. Keep CLI argument parsing and filesystem writes at the entry points, and keep imports free of training, downloading, and plot generation. Pass the seed and run settings explicitly. Use temporary paths in tests and save outputs only after a run produces a complete result. Prefer the existing PyTorch and standard-library tools for seeding, loading, tests, and CSV output. The notebook can use the same figure functions for exploration.

Implement in vertical slices. For each behaviour, write a focused test, verify it catches the missing or incorrect behaviour, then implement and rerun it. First make the toy checks executable, then run a single short training and evaluation path. Complete the core evaluation and figure smoke checks before running the full sweep. Use the validation-only pilot to check runtime and freeze the shared training budget and evaluation settings before opening the official test results.

## File responsibilities

| File | Owns |
| --- | --- |
| `transforms.py` | Immutable transform settings, deterministic pixel transformations, and seeded sampling of augmentation settings. |
| `data.py` | Shared MNIST splits, item IDs, and per-condition loaders. |
| `model.py` | CNN layers, shape contract, and classification logits. |
| `train.py` | One run's optimisation, clean validation, epoch history, and best checkpoint. |
| `evaluate.py` | Prediction records, matching of clean and transformed images, and sample-level counts. |
| `run_experiments.py` | Core and optional extension views, seed loop, checkpoint reuse, and result export. |
| `experiments/angle_sweep.py` | Signed rotation angles to add to the evaluation grid. |
| `experiments/grid_vs_arbitrary.py` | Exact grid rotations and matched nearest versus bilinear views. |
| `experiments/augment_range.py` | Views and labels for inside/outside the recorded augmentation ranges. |
| `tests/test_equivariance.py`, `tests/test_pooling_invariance.py` | Small deterministic checks for the mathematical claim and counterexamples. |
| `tests/test_transforms.py`, `tests/test_evaluate.py`, `tests/test_reproducibility.py` | Transform contracts, paired metrics, data splits, checkpoint replay, and unique evaluation rows. |
| `plot_results.py` | Aggregate the saved results and export the report figures and summary table. |
| `notebooks/figures.ipynb`, `README.md` | Inspect the exported analysis and document commands, settings, and acknowledgements. Keep the existing dependency files. |

## Review focus

- **Boundary disagreement** — Wrap-around moves pixels to the opposite edge. Realistic digit shifts discard pixels outside the canvas. Test both and count clipped examples explicitly.
- **Rotation direction and resampling** — A sparse test pattern catches sign errors. Compare interpolation methods at the same angle and scale.
- **Leakage** — Use clean validation for checkpoint selection. Development runs evaluate a second slice of validation with a different set of IDs from the checkpoint selection slice.
- **Alignment and weighting** — Reject mismatched IDs or labels in paired arrays and pool raw counts across uneven batches.
- **Seed and artifact reuse** — Reset the seed per training run, keep augmentation randomness independent of sample ordering, and check checkpoint metadata before evaluation.

## Task 1 — Pin down the mathematical cases

**Files** — `tests/test_equivariance.py` and `tests/test_pooling_invariance.py`.

For the report, derive stride-1 equivariance by substituting the shifted input into the shared filter sum. At spatial index `i`, both orders evaluate `sum_j w[j] * x[i + j - a]`. Global averaging is invariant to a circular shift because it permutes the same values.

- [ ] Implement `test_circular_stride_one_convolution_commutes_with_shift`. Use a nonconstant length-8 signal and a fixed length-3 kernel. With explicit circular padding and valid convolution, compare `conv(roll(x, a))` with `roll(conv(x), a)` for signed offsets `-2, -1, 1, 2`. Assert equality to `atol=1e-6`.
- [ ] Implement `test_zero_boundary_changes_the_result`. With input `[1,0,0,0]` and kernel `[1,1,1]` under zero padding, shifting right then convolving gives `[1,1,1,0]`. Convolving then right-shifting with zeros gives `[0,1,1,0]`. Assert both values and the boundary mismatch.
- [ ] Implement `test_global_average_invariant_under_wrap` and `test_stride_two_pooling_depends_on_shift_alignment`. On `[0,1,2,0]`, the average stays `0.75`. With max pooling of window and stride 2, the original map gives `[1,2]`, a circular one-pixel shift gives `[0,2]`, and a circular two-pixel shift gives `[2,1]`. The final map equals a one-cell shift of the pooled original.
- [ ] Run `python -m unittest discover -s tests -p "test_*invariance.py" -v` and `python -m unittest discover -s tests -p test_equivariance.py -v`. Expect four passing checks in total. Keep `torch.roll` confined to circular diagnostics.

## Task 2 — Implement the transformation contract

**Files** — `transforms.py` and `tests/test_transforms.py`.

**Interfaces** — A frozen `TransformSpec(dx=0, dy=0, angle_deg=0.0, scale=1.0, interpolation="bilinear")`. Implement `apply_transform(images: Tensor, spec: TransformSpec) -> Tensor` and `sample_augmentation(condition: str, generator: torch.Generator) -> TransformSpec`. Accept a float `[C,H,W]` tensor or a `[B,C,H,W]` batch on a square canvas. Use `dx > 0` for right, `dy > 0` for down, positive angles for counter-clockwise, and scale above one for zooming in.

**Sampler decision** — Use separate training conditions for rotation and scaling. `rot_aug` samples an angle from `−15°` to `+15°` with scale fixed at `1.0`. `scale_aug` samples a scale from `0.90` to `1.10` with angle fixed at `0°` so we can measure the effect of each augmentation separately.

- [ ] Add tests for exact identity, horizontal and vertical impulse movement, complete off-frame movement producing all zeros, and edge movement without wrap. In a square image put an impulse above the centre and verify a +90° rotation moves it left. Assert equality between batch results and individual results. Reject non-positive scales, non-finite angle or scale, and unknown interpolation or condition.
- [ ] Write exact integer shifts with overlap slices and zero fill. Use `torch.rot90` for pure quarter-turns. For other angles or non-unit scales, use one centred Torchvision tensor affine operation with `angle=-angle_deg` after normalising the angle, zero shear, and the selected tensor interpolation. The affine API's positive angle is clockwise. If a view combines geometry with a shift, apply the integer shift after the rotation and scaling. Keep the input tensor unchanged.
- [ ] Draw augmentation settings using the supplied generator and the training ranges above. Test that equal generator seeds yield identical settings, that `baseline` is always identity, and that each condition stays within its specified ranges. Verify nearest and bilinear can differ at the same non-grid angle on a sparse image.
- [ ] Run `python -m unittest discover -s tests -p test_transforms.py -v`. Confirm output shape, dtype, and pixel range are preserved for the geometric views.

## Task 3 — Load MNIST and define the CNN

**Files** — `data.py`, `model.py`, and `tests/test_reproducibility.py`.

**Interfaces** — `load_splits(data_dir: Path, *, smoke: bool = False) -> DatasetSplits` and `make_loaders(splits: DatasetSplits, *, condition: str, seed: int, batch_size: int = 128) -> Loaders`. Both records expose `train`, `validation`, and `evaluation`. Each item is `(image, target, source_index)`. `DigitCNN.forward(images: Tensor) -> Tensor` returns `[B,10]` logits.

- [ ] Load the pre-staged dataset through `torchvision.datasets.MNIST` from `data/` with downloads disabled in the training path. Load each original MNIST split once per invocation. Convert each returned digit to float `[1,28,28]` in `[0,1]`. Construct the partition with a separate fixed split generator. Keep validation and evaluation clean and in stable order, and attach augmentation to a per-condition training wrapper. Use `num_workers=0` for the local Windows CPU runs and seed the independent order and augmentation generators with `seed + 1000` and `seed + 2000` respectively.
- [ ] In smoke mode use `512` training images, the first `128` validation IDs for selection, and the next `128` validation IDs for evaluation. Reserve the official test loader for production. Report a missing dataset path with the setup command in the README.
- [ ] Build `Conv2d(1,16,3,padding=1) → ReLU → MaxPool2d(2) → Conv2d(16,32,3,padding=1) → ReLU → MaxPool2d(2) → Flatten → Linear(32*7*7,10)`. Keep the convolution/pooling modules accessible for diagnostics. Feed raw logits to cross-entropy.
- [ ] Add assertions that the same split is reused across conditions, training and validation IDs are disjoint, smoke selection and evaluation IDs are disjoint, and evaluation IDs and labels match across conditions. Check that two example inputs give two rows of ten finite logits. Run `python -m unittest discover -s tests -p test_reproducibility.py -v`.

## Task 4 — Train and evaluate one checkpoint

**Files** — `train.py`, `evaluate.py`, `tests/test_evaluate.py`, and `tests/test_reproducibility.py`.

**Interfaces** — `train_one(train_loader: DataLoader, validation_loader: DataLoader, *, condition: str, seed: int, epochs: int, learning_rate: float, checkpoint_path: Path) -> TrainResult`. `TrainResult` has `best_epoch`, `best_validation_accuracy_pct`, and `history` with one row per epoch. `load_checkpoint(path: Path, *, condition: str, seed: int) -> DigitCNN`. `predict(model: DigitCNN, loader: DataLoader, *, view: TransformSpec = TransformSpec()) -> Predictions`. `Predictions` has CPU `ids`, `targets`, and `labels` tensors. `score_pair(clean: Predictions, transformed: Predictions) -> dict`.

- [ ] Adapt the practical's batch loop and validation-based selection. Reset the PyTorch seed before constructing the model in each run. Use deterministic CPU execution with a fixed thread count of `2` for comparisons. Keep the earliest epoch with maximum clean validation top-1 accuracy and run the full budget for every production condition. On completion, write the winning state dict, seed, condition, split seed, completed epoch count, validation epoch and score, and training settings to a temporary sibling file, then replace the final checkpoint. Collect sample-weighted loss and top-1 accuracy in the epoch history. Reload weights and validate metadata before the test phase.
- [ ] Implement prediction in evaluation mode under inference mode. Apply the specified view after loading the clean tensor so the underlying source ID and target stay the same. Count outcomes per example. In `score_pair` assert matching IDs and targets and handle empty predictions explicitly. Return `n`, `clean_accuracy_pct`, `accuracy_pct`, `drop_pp`, and `agreement_pct`.
- [ ] In `tests/test_evaluate.py`, add a small pairing test with labels `[2,1,0]`, clean predictions `[2,1,1]`, transformed predictions `[1,1,0]`. Expect two correct in each view, a drop of zero, and agreement of one third. Use uneven batch sizes `2+1` and assert the combined result equals a single batch. Check that reordered IDs are rejected.
- [ ] Train a tiny synthetic or smoke subset twice with the same seed and new loaders. Verify identical validation selection and predictions from reloaded checkpoints on this CPU setup. Assert a checkpoint tagged with the wrong condition or seed is rejected. Run the test suite with `python -m unittest discover -s tests -v`.

## Task 5 — Run the core evaluation matrix and export evidence

**Files** — `run_experiments.py` and `tests/test_reproducibility.py`.

**Interfaces** — `main(argv: Sequence[str] | None = None) -> int`. Support `--data-dir`, `--checkpoint-dir`, `--results-dir`, `--evaluate-only`, `--with-extensions`, and `--smoke`. Evaluation-only mode accepts `--settings-path`, defaulting to `results/core/settings.json`.

- [ ] Train one checkpoint for each of the four conditions and five seeds, for `20` checkpoints total. Write checkpoints under `checkpoints/core/` and `settings.json` and `metrics.csv` under `results/core/` by default. Record the split, epoch budget, model, optimiser, seeds, augmentation, environment, and view settings. Use the saved configuration in evaluation-only mode. During a training rerun, reuse each completed checkpoint whose metadata matches all effective training settings. Raise a clear error on a mismatch and direct the caller to a fresh checkpoint directory. Require a fresh results path for replay.
- [ ] Compute clean predictions once per checkpoint. Compare each transformed view to that same prediction record. Write one CSV row per unique condition, seed, and view with `condition, seed, transform, dx, dy, angle_deg, scale, interpolation, is_core, n, clean_accuracy_pct, accuracy_pct, drop_pp, agreement_pct`. The clean row is itself a core view. Use `interpolation=none` for clean images, exact integer shifts, and exact quarter-turns.
- [ ] Use already-computed predictions for two diagnostics. For large rotations, write per-class counts, correct counts, and `6↔9` confusion counts in `per_class.csv`. For shifts, compare the clean digit's foreground extent with the output boundary and write clipped/fully visible counts and accuracy to `shift_boundary.csv`. Treat these subgroup differences as descriptive, since the image groups can differ before transformation.
- [ ] Run `python run_experiments.py --smoke`. Use one seed and one epoch for all four conditions, on the development split from Task 3. Include clean, `±1` and `±2` pixel shifts, `±30°` rotations, and `0.80`/`1.20` scales where applicable. Write `outputs/smoke/checkpoints/` and `outputs/smoke/results/`. Verify that all four checkpoints can be reloaded and have paired metric rows. Rerun using the existing checkpoints and a fresh results path and confirm the files retain their timestamps. This smoke run stays within the training/validation corpus.
- [ ] Test the core view generator without training. It must produce `200` distinct rows across five seeds: `40` condition, seed, and view rows per seed across the four conditions. Include every baseline/intervention pair anticipated by the report. Integration-test checkpoint and row counts using smoke mode.

## Task 6 — Add the extension views and run the held-out evaluation

**Files** — `experiments/angle_sweep.py`, `experiments/grid_vs_arbitrary.py`, `experiments/augment_range.py`, and `run_experiments.py`.

**Interfaces** — Each extension exposes `views() -> dict[str, list[tuple[str, TransformSpec]]]`, keyed by training condition. Keep these modules concerned with selecting views. The runner handles loading, prediction, and export.

- [ ] Add the angle sweep for `baseline` and `rot_aug` at `±5°, ±10°, …, ±45°`. Use the existing clean row as the `0°` reference and keep both signs.
- [ ] Add exact `90°, 180°, 270°` rotations for the baseline. For the interpolation comparison, evaluate nearest and bilinear on the same images at `±30°, ±37°` and scales `0.80` and `1.20`. The angle comparison covers the grid question descriptively. The matched-angle and matched-scale comparisons control for transformation magnitude.
- [ ] Provide the augmentation-range view set in `augment_range.py` and reuse it when filtering the figures. Compare `±10°, ±15°` inside the `rot_aug` training range with `±30°, ±45°` outside it, pairing `rot_aug` with `baseline`. Use `0.90` and `1.10` as in-range scale views and `0.80` and `1.20` as out-of-range views, pairing `scale_aug` with `baseline`. Include the limits in the inside group and pair each condition at the same seed and view.
- [ ] With `--with-extensions`, take the union of the core and requested extension views per condition. Deduplicate by transform family and numeric settings using a single in-memory dictionary. Preserve `is_core` when an extension repeats a core view. Unit-test the combined grid against the unique view sets from the four core conditions and extensions, and keep all `200` core rows. The runner evaluates each unique checkpoint/view once.
- [ ] After the validation and figure smoke checks pass, freeze the settings and run `python run_experiments.py --with-extensions`. Expect `20` checkpoints and `10,000` paired images per test row. Use `python run_experiments.py` for the core-only run. To repeat evaluation from an existing full set of checkpoints, use `python run_experiments.py --evaluate-only --with-extensions --results-dir outputs/replay`. Confirm the replay preserves checkpoint timestamps and that metrics agree in this environment.

## Task 7 — Generate figures and assemble the submission evidence

**Files** — `plot_results.py`, `notebooks/figures.ipynb`, and `README.md`.

**Interface** — `main(argv: Sequence[str] | None = None) -> int` in `plot_results.py`, with `--results-dir` and `--output-dir`. Read the metrics and settings without importing the training runner. Use a headless Matplotlib backend so figures can be generated from PowerShell or a fresh checkout.

- [ ] Read `metrics.csv` and `settings.json` and check unique keys and expected seed coverage. Aggregate over training seeds. When a report row combines the two signs of a severity, average those signs within each seed first. Pair improvements as augmented accuracy minus baseline accuracy at the same seed and view. Show between-seed sample standard deviation and the individual paired differences. Omit variability bars for the one-seed smoke output.
- [ ] Export the core plots `translation_robustness.pdf` and `rotation_scale_robustness.pdf`, with matching 300 dpi PNGs. For translation, use signed pixel offsets with separate panels for accuracy and agreement. Use each checkpoint's clean row for the zero-shift and zero-angle references and for scale 1. Compare `baseline` with `rot_aug` on rotation views and with `scale_aug` on scaling views. Mark each augmentation's training range. Use the common signed angle sweep when extensions are present. Keep exact quarter-turns and the nearest-versus-bilinear controls in the notebook's diagnostic views. Show the effect of the pooling grid with the toy example as a small table or caption. Keep labels and legends readable at report size.
- [ ] Export `core_summary.csv` using the predetermined clean scores and signed groupings at `|dx|=2` and `|angle|=30°`, plus separate scale values `0.80` and `1.20`. Include the number of seeds and the mean and standard deviation of the paired difference for transformed views. Summarise the matched interpolation and class diagnostics in the notebook when the extension rows exist. Use those diagnostics in the report where they qualify the main figures.
- [ ] Run `python plot_results.py --results-dir outputs/smoke/results --output-dir outputs/smoke/figures` before production. Check the PDFs, PNGs, and summary CSV are produced from saved metrics and readable. After the full run, regenerate using `python plot_results.py --results-dir results/core --output-dir outputs/figures`. The notebook can preview the exported results and call the same plotting functions.
- [ ] Keep the report's claim tied to the evidence. Use the early LeCun papers to state the original claim and its qualifications. Use [Goodfellow, Bengio, and Courville, Chapter 9, §§9.2–9.3](https://www.deeplearningbook.org/contents/convnets.html) as evidence of how later teaching distinguishes convolutional equivariance from approximate local pooling invariance. Trace formal treatment and empirical limits with Cohen and Welling and Zhang. Quantify what the experiment observed, discuss alternate explanations, and limit conclusions to the sampled transforms, architecture, and data. Refer to each supporting figure in the main text.
- [ ] Record the successful setup, test, smoke, full-run, and plot commands in the README, along with the actual run settings and reused code. Prepare the separate code ZIP with code, dependency files, experiment settings, and reproduction instructions. Give access instructions for MNIST and checkpoints. Keep the LNCS report within the brief's four main pages, four supporting pages, and one contribution/declaration page. Record the group's verified use of GenAI in the declaration.
