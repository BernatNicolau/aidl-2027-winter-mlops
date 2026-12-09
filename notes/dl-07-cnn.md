# Convolutional networks (CNN)

## Why a CNN for images

- An MLP flattens the image (`64*64 = 4096` numbers) and loses the 2D structure; it has to
  memorise each pattern at each position. A convolution slides a small kernel over the image
  and **shares the same weights across all positions**, so it learns local features (strokes,
  corners) once and reuses them. Far fewer parameters in the feature part, better
  generalisation. Session 2: MLP reached train 99.9% vs val ~83%, an architecture limit.

## Building blocks

- `Conv2d(in_channels, out_channels, kernel_size=3, padding=1)`: `in_channels` is 1 for a
  grayscale image, then the previous layer's `out_channels`. Parameters:
  `in * out * k * k + out`.
- Kernel 3x3 is the standard default: stacked 3x3 layers grow the receptive field (two see
  5x5, three see 7x7) with fewer weights than one large kernel. Not usually tuned.
- Output size: `floor((H + 2*padding - kernel) / stride) + 1`. With `k=3, padding=1,
  stride=1` height and width are unchanged ("same" padding).
- `MaxPool2d(2)` halves height and width (keeps the strongest activation per 2x2 window).
- Typical block: `Conv2d -> (BatchNorm2d) -> ReLU -> MaxPool2d(2)`. Stack blocks so the
  **channels grow while the spatial size shrinks** (fewer positions, more features each).
- Input of a conv layer is `[B, C, H, W]`: do **not** flatten before the conv part. Flatten
  once between the conv part and the Linear head (`torch.nn.Flatten()`).

## Shape trace (session 2, 64x64 input, 3 blocks, channels 1 -> 16 -> 32 -> 64)

```
[B, 1, 64, 64] -> [B, 16, 32, 32] -> [B, 32, 16, 16] -> [B, 64, 8, 8]
-> flatten [B, 4096] -> Linear -> ReLU -> Dropout -> Linear -> [B, 15]
```

- The first `Linear` of the head must take `channels_last * (H / 2^n_pools) * (W / 2^n_pools)`
  = `64 * 8 * 8`. Mismatch gives `mat1 and mat2 shapes cannot be multiplied`. Check by
  printing `x.shape` after each block on a dummy batch. Alternatives: `LazyLinear` (infers the
  input size on the first forward pass) or `AdaptiveAvgPool2d(1)` (global average pooling,
  independent of image size).
- Keep the model's constructor arguments (`hidden_size`, `output_size`, `dropout`) so the
  same train/eval functions and `config` work unchanged. Structure with two `Sequential`
  parts (`features`, `classifier`) and a `forward` that chains them.

## Gotchas found in practice (session 2)

- `MaxPool2d(k)` uses `stride=k` by default, so `MaxPool2d(3)` divides the size by 3
  (64 -> 21 -> 7 -> 2 after three pools, giving `[B, 64, 2, 2]` = 256 features), not by 2.
  Use `MaxPool2d(2)` to halve (64 -> 32 -> 16 -> 8).
- `Linear(in_features, ...)` needs an `int`: `math.sqrt(...) / 2` returns a float and fails
  with `TypeError: ... type must be tuple of ints, but got float`. Use `//` or `int()`.
- `/` is **true division** in Python (always a float, `64 / 2 / 2 / 2 == 8.0`); use `//`
  for sizes. With `//` the session-2 CNN gives `[B, 64, 8, 8]` and logits `[B, 15]`.
- Parameter count: the conv layers are tiny (`1*16*9+16`, `16*32*9+32`, `32*64*9+64`
  = 160 + 4,640 + 18,496 weights); the `Linear(4096, 128)` head holds most of the model, so
  the session-2 CNN (549,647 params) is about the same size as the MLP (526,351). A better
  CNN result therefore comes from the architecture, not from extra capacity.
- Avoid hardcoding `/2/2/2` to match the number of blocks: it silently goes out of sync when
  `block` changes. Either pass the image side as an argument (`image_size // 2**n_blocks`) or
  **measure** it: run `torch.zeros(1, C, H, W)` through the conv part under `torch.no_grad()`
  in `__init__` and use `.numel()`.
- Do not register the same sub-modules twice (`self.features`, `self.classifier` and again
  inside `self.model = Sequential(self.features, self.classifier)`): `parameters()`
  de-duplicates, but `state_dict()` then holds two key sets for the same weights. Chain them
  in `forward` (`self.classifier(self.features(x))`) or keep a single `Sequential`.
- Name arguments by what they mean: `input_size` as flattened pixel count (MLP) vs image
  side length (CNN) is confusing; use `image_size` for the side.
- Always check the model with a dummy batch (`model(torch.randn(4, 1, 64, 64)).shape ==
  [4, 15]`) and print the feature-map shape after the conv part.

## Measured on session 2 (same split and seed, Adam, 8 epochs)

| model | lr | train loss / acc | val loss / acc |
|---|---|---|---|
| 3 conv blocks + MLP head | 0.01 | 2.709 / 0.067 | 2.709 / 0.061 (collapsed) |
| same | 1e-3 | 0.095 / 0.969 | 0.218 / 0.925 |
| same + `BatchNorm2d` after each conv | 1e-3 | 0.045 / 0.986 | 0.052 / 0.988 |
| same + BatchNorm + dropout 0.3 in the head | 1e-3 | 0.064 / 0.980 | 0.069 / 0.976 |

- Dropout 0.3 slightly lowered val accuracy at 8 epochs: train and val are still close (no
  overfitting yet), so there is nothing for dropout to fix. Add regularisation when the
  train/val gap opens, not before.

- The MLP baseline reached ~83% val accuracy; the CNN at a sane `lr` reaches 92.5%, with
  BatchNorm 98.8%, at nearly the same parameter count (~550k): the gain is architecture.
- `lr=0.01` with Adam made the CNN collapse to chance (loss = `ln(15)`); see the diagnosis
  in [dl-04-training-loop](dl-04-training-loop.md). BatchNorm also makes training much less
  sensitive to `lr`. Put `lr` in the search (`loguniform(1e-4, 1e-2)`).

## Nesting `Sequential`

- `Sequential` is an `nn.Module`, so `Sequential` can contain other `Sequential`s (a `block`
  returning a `Sequential`, `features` and `classifier` as `Sequential`s inside a
  `Sequential`). Data simply passes through in order; it is equivalent to one flat list.
  Verified for the session-2 CNN: shapes correct, parameters counted once, gradient reaches
  the first conv layer.
- Local variables (`features = Sequential(...)`) that are only placed inside `self.model` are
  registered once. Names in `state_dict()` are then paths through the nesting
  (`model.0.0.0.weight`), hard to read. Keeping `self.features` / `self.classifier` as
  attributes and chaining them in `forward` gives readable names (`features.0.0.weight`,
  `classifier.1.weight`); just do not also wrap them in a second `Sequential` attribute.
- `named_children()` shows what a module directly holds; `state_dict()` keys show the full
  paths; both are quick checks of the structure.

## Tuning and expectations

- Tunable: base channel count, number of blocks, head `hidden_size`, `dropout`; also
  `weight_decay`, `lr`. Keep kernel at 3. For configurable depth take a tuple
  (`channels=(16, 32, 64)`) and build the blocks in a loop.
- `BatchNorm2d` between conv and ReLU speeds up and stabilises training (needs
  `model.eval()`; see [dl-03-pytorch-models-and-loss](dl-03-pytorch-models-and-loss.md)).
- Slower per epoch than an MLP (convolutions cost more compute) but usually clearly more
  accurate on images; overfitting is still possible, so keep dropout / weight decay and
  compare against the baseline on the same split and seed
  ([dl-06-overfitting-and-regularization](dl-06-overfitting-and-regularization.md)).
