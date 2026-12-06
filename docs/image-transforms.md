# Image transforms for the MNIST experiment

## What are we trying to find out?

Imagine a CNN predicts **7** for a handwritten digit. If we move the same image
two pixels to the right, does the model still predict **7**? What happens if we
turn the digit or make it bigger? We can compare the model's predictions on the
original and transformed versions of the same image.

The experiment will also compare models trained on original images with models
trained on transformed images. Giving the model these extra variations during
training is called **data augmentation**. Using the same transform code for
training and evaluation gives us consistent rules for moving and resampling
pixels. [Transform code](../transforms.py)

## How `transforms.py` works

`TransformSpec` describes the change. `apply_transform` takes those settings and
applies them to one image or a batch of images. For MNIST, the canvas stays
`28 × 28`, even when the digit gets bigger or smaller. The original image stays
available for comparison.

| Setting | What it means | Example |
| --- | --- | --- |
| `dx`, `dy` | Move by whole pixels. Positive `dx` moves right and positive `dy` moves down. | `dx=2` moves right by two pixels. |
| `angle_deg` | Rotate around the centre. Positive angles turn anticlockwise. | `angle_deg=37` turns by 37°. |
| `scale` | Zoom around the centre. `1.0` keeps the size. | `1.2` zooms in and `0.8` zooms out. |
| `interpolation` | Choose how to estimate a value between pixels. The default is `bilinear`. | `nearest` copies the closest pixel value. |

The settings reject angles or scales such as infinity, scales of zero or below,
and unsupported interpolation modes. A default `TransformSpec()` keeps every
pixel in its original position.

### How the pixels move

1. **Rotate and zoom.** A quarter-turn at the original scale moves each pixel
   to an exact position on a square grid. The code uses `torch.rot90` for that
   case. Other angles and zoom levels use one Torchvision `affine` call so
   rotation and scaling can be done together. The code flips the angle's sign
   because Torchvision's `affine` uses positive angles for clockwise turns.
2. **Shift.** The code starts with a black canvas and copies the part of the
   image that still fits after moving it. For example, shifting the row
   `[0, 1, 0, 1]` one pixel right gives `[0, 0, 1, 0]`. The rightmost pixel
   falls off the edge, and the newly exposed position on the left is filled
   with `0`. If the entire image moves off the canvas, the result is all zeros.

### Why interpolation matters

After a 37° rotation, an output pixel can get its value from a spot between
pixels in the original image. Imagine that spot is three-quarters of the way
from a black pixel (`0`) to a white pixel (`1`).

- **Nearest** copies the white pixel because it is closer. The result is `1`.
- **Bilinear** blends the values. Along that row, the result is `0.75`.
  In a two-dimensional image it also blends vertically, using up to four
  surrounding pixels.

Both modes can use the same angle and still produce different-looking strokes.
Comparing them at the same angle lets us test whether the choice of interpolation
affects the CNN's predictions.

## What the tests check

The tests use tiny images with a few known pixel values. For example, a bright
pixel above the centre should move to the left after a positive 90° turn. That
makes a mistake in the rotation direction easy to spot.

| Tests | What they check and why |
| --- | --- |
| `TranslationTests` | Default settings keep pixel values. Shifts move pixels in the expected direction, drop pixels at the edge, and leave the original image alone. Shifting a batch gives the same results as shifting its images separately. |
| `QuarterTurnTests` | Positive and negative turns go in the expected directions. When a shift and a rotation are both requested, the rotation comes first. |
| `AffineTransformTests` | Angles such as `37°` and `397°` give the same result. A `2×` zoom doubles the distance from the centre to the bright pixel. Nearest and bilinear give different values at the same angle. The batch test checks size, numeric type, pixel range, and that the original stays unchanged. Invalid settings raise an error. |

These tests check that we create the intended images. The MNIST experiment will
tell us how the trained CNN responds to those images. [Transform tests](../tests/test_transforms.py)

## Run the tests

Run these commands in PowerShell from the `COMP0090-Group-Coursework` folder.
The tests use small generated images and can run without downloading MNIST.

```powershell
# Transform tests only
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_transforms.py" -v

# Full suite, including the convolution and pooling checks
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```
