# Translation checks

Imagine sliding a handwritten digit to the right. An early CNN layer is
**translation-equivariant** if its feature map follows the digit to the right.
The classifier's predicted label is **translation-invariant** if it stays the
same. These tests use short rows of numbers so we can see what individual
operations do before training a CNN.

## 1. Convolution follows a circular shift

The test compares two routes using the same three-weight filter and stride 1.
Stride 1 means the filter moves one position at a time.

```text
Route A   input → shift → convolve
Route B   input → convolve → shift
```

A circular shift wraps values around. For example, `[1, 2, 3, 4]` shifted right
by one becomes `[4, 1, 2, 3]`. Circular padding lets the filter also see across
the boundary. The same values therefore travel together in each filter window,
and the same weights give the same result at the window's new position.

The test compares the entire feature map for shifts of one and two positions
in both directions. The two routes agree for all four shifts. The window
argument explains why the result holds for any integer circular shift.
[Convolution tests](../tests/test_equivariance.py)

## 2. Filling the edges with zeros can break equivariance

The test starts with `[1, 0, 0, 0]` and uses a filter that adds three neighbouring
values. A right shift drops the last value and fills the first position with
zero. The convolution also uses zeros outside the row.

| Order | Intermediate row | Final row |
| --- | --- | --- |
| Shift, then convolve | `[0, 1, 0, 0]` | `[1, 1, 1, 0]` |
| Convolve, then shift | `[1, 1, 0, 0]` | `[0, 1, 1, 0]` |

In the first route, the first filter window is `[0, 0, 1]`, so it produces `1`.
In the second route, the shift itself puts a `0` in the first output position.
This single counterexample shows that exact equivariance can fail at a finite
boundary. [Convolution tests](../tests/test_equivariance.py)

## 3. Global averaging stays the same under a circular shift

The test averages all four values in `[0, 1, 2, 0]`, giving `3 / 4 = 0.75`.
After circular shifts of one and two positions, the average is still `0.75`.
Any circular shift keeps the same values and only changes their order. Since
the sum and the number of values stay the same, so does the mean.
[Pooling tests](../tests/test_pooling_invariance.py)

## 4. Max pooling depends on where the windows start

Max pooling takes the largest value in each window. A window size of 2 and
stride of 2 split the row into adjacent pairs at fixed positions.

| Circular shift | First pair | Second pair | Pooled output |
| --- | --- | --- | --- |
| None | `[0, 1]` | `[2, 0]` | `[1, 2]` |
| Right by 1 | `[0, 0]` | `[1, 2]` | `[0, 2]` |
| Right by 2 | `[2, 0]` | `[0, 1]` | `[2, 1]` |

After one position, the `1` and `2` share a window and the `1` disappears from
the output. After two positions, the original pairs move together, so the
pooled output shifts by one position. The example shows why a shift that aligns
with the pooling windows can behave differently from one that crosses them.
[Pooling tests](../tests/test_pooling_invariance.py)

## How this connects to the report

These examples support a claim about individual operations and their boundary
rules. The later MNIST experiment will measure how often the full classifier
keeps the same prediction under translation, rotation, and scaling. It will
also measure how training with augmentation affects accuracy on those images.

## Reproduce the checks

Run these from the repository root with the project environment set up. The
checks use synthetic inputs and run without MNIST or trained checkpoints.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_equivariance.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_pooling_invariance.py" -v
```

Expect two passing tests from each command. The two-route convolution
comparison follows the approach in the COMP0090 TiA 3 equivariance exercise.
