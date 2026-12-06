# Task 3 — MNIST data and CNN

We want to measure whether training with shifted, rotated, or resized digits
makes CNN predictions more robust. Every condition uses the same CNN and the
same underlying images, so we can compare the effects of the training
augmentation.

## How we prepare the data

`data.py` uses a fixed seed (`2026`) to split the official MNIST
training set into 55,000 training images and 5,000 validation images. The
official 10,000 test images are reserved for final evaluation. For a quick
development run (`smoke=True`), we use 512 training images and two separate
groups of 128 from the validation split. One group is for validation and the
other is for smoke evaluation. [Data loader](../data.py)

Each example contains a `1 × 28 × 28` grayscale image, its digit label, and its
original MNIST index. Keeping the index lets us match the same digit before and
after a transformation. For a given training seed, all conditions see the same
shuffled training order. A separate generator chooses the augmentation, so
drawing a transform leaves that order alone.

| Training condition | What changes in the image |
| --- | --- |
| `baseline` | The original image is used |
| `shift_aug` | The digit shifts by up to two pixels on each axis |
| `rot_aug` | The digit rotates by up to 15° in either direction |
| `scale_aug` | The digit is resized using a factor between 0.90 and 1.10 |

The validation and evaluation loaders return clean images in a fixed order.
[Image transform guide](image-transforms.md)

## What the CNN does

`model.py` uses two blocks, each with a `3 × 3` convolution, ReLU, and `2 × 2`
max pooling. The first block produces 16 feature maps and the second produces
32. Pooling reduces the maps from `28 × 28` to `14 × 14` to `7 × 7`. The CNN
flattens the final maps and uses one linear layer to produce ten digit scores.
The pooling windows start at fixed positions, so even a small shift can change
which features are kept. [CNN code](../model.py) · [Translation checks](translation-checks.md)

## What we checked

`tests/test_reproducibility.py` checks the
split sizes and separation, matching image IDs and labels across conditions,
clean validation and evaluation, and repeatable batches with the same seed.
It also checks the missing-data message and verifies that two input images
produce two rows of ten finite scores. [Task 3 tests](../tests/test_reproducibility.py)

## Suggested wording for the report

We used a fixed split of 55,000 MNIST images for training and 5,000 for clean
validation, with the official 10,000-image test set reserved for final
evaluation. All conditions shared the same two-block CNN and, for each seed,
the same training image order. The four conditions used original images,
random shifts, random rotations, or random scaling during training. We retained
each image’s original index to pair predictions on clean and transformed test
images.
