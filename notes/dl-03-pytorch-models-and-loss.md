# PyTorch: models and loss

## Classification loss

- `CrossEntropyLoss(logits, target)`: logits are raw scores `[B, n_classes]` (no softmax;
  it is applied inside), target is class indices `[B]` of dtype `long` in `0..n_classes-1`.
- `CrossEntropyLoss` = `log_softmax` + `NLLLoss` (stable). Do **not** apply softmax before it:
  no error, but softmax effectively runs twice, gradients are squashed and training stalls
  (silent bug). Accuracy does not need softmax either: `argmax` of logits equals `argmax` of
  probabilities. Use `torch.softmax(logits, dim=1)` only when you want probabilities
  (confidence, thresholds) at inference. Pairing: `BCEWithLogitsLoss` for binary/multi-label
  takes logits too (sigmoid inside).
- Argument order is a convention, not a rule: PyTorch losses are `(input, target)` =
  `loss_fn(logits, y)`; `sklearn.metrics.accuracy_score(y_true, y_pred)` is truth first. Check
  each signature or use keywords. Wrong order does not always raise (shape/dtype error for the
  loss, a meaningless number for a metric).
- A label outside that range gives `IndexError: Target N is out of bounds`.
- Sanity check: a randomly initialised model should start near `ln(n_classes)`
  (15 classes: about 2.71).

## Regression loss

- `MSELoss(pred, target)`: mean of squared differences; prediction and target must have
  the same shape (`[B, n_outputs]`) and a float dtype. No class indices here.
- Session 1 target: all zeros, so the loss is just the mean squared output; it starts near
  the output variance and decays towards 0 as the net learns to output 0.

## Models

- A simple start is an MLP: `Flatten -> Linear -> ReLU -> Linear(…, n_classes)`.
- The first `Linear`'s input size must equal the flattened input size, e.g.
  `channels * height * width`. Mismatch error:
  `mat1 and mat2 shapes cannot be multiplied (4x4096 and 784x128)`.
- Do not hardcode sizes: take `input_size`, `hidden_size`, `output_size` as arguments so
  they can be tuned as hyperparameters. `LazyLinear` infers the input size on the first
  forward pass, but the model has no weights until it has run once.
- The number of channels is never "checked": it is baked into the input size, and a
  wrong channel count fails with a shape error.
- Activations (`ReLU`, `Tanh`) between `Linear` layers give non-linearity; two stacked
  `Linear` layers without one collapse to a single linear map. Do not put one after the
  last layer when the loss expects raw logits / unbounded outputs.
- **Normalization layers** rescale a layer's output to about zero mean / unit variance, then
  apply a learnable scale `gamma` and shift `beta` per feature. Why: the input distribution of
  each layer keeps shifting as earlier weights change; normalizing gives faster, more stable
  training and tolerates a higher `lr`.
  - Formula: `y = gamma * (x - mean) / sqrt(var + eps) + beta`; `gamma=1, beta=0` at the start
    (pure standardisation, like `StandardScaler` but inside the network at every layer), then
    learned, so the layer can undo the normalisation if useful.
  - Mental model: view the layer output as a table, rows = samples, columns = features.
    **BatchNorm** takes mean/std down each **column** (over the batch); **LayerNorm** along
    each **row** (over one sample's features). Demo on `[[1,100,.1],[2,300,.3],[3,200,.2],
    [4,400,.4]]`: BatchNorm makes every column `[-1.34,-0.45,0.45,1.34]` despite the very
    different scales; LayerNorm makes each row mean 0 / std 1. `BatchNorm2d` uses, per
    channel, all samples and all pixel positions (`B*H*W` numbers).
  - BatchNorm in `train()` uses the batch statistics and updates running averages
    (`momentum=0.1`: after one batch `running_mean` moves 10% of the way); in `eval()` it uses
    the running averages, so a prediction does not depend on the rest of the batch. A train
    batch of 1 raises `Expected more than 1 value per channel`. LayerNorm has no running
    stats and no train/eval difference.
  - Cost: only `2 * channels` parameters (`gamma`, `beta`); session 2 CNN +224 params. Effect
    measured: val acc 92.5% -> 98.8% (see [dl-07-cnn](dl-07-cnn.md)). BatchNorm adds mild
    regularisation from batch noise.
  - `BatchNorm1d(features)`: statistics per feature over the **batch** (for `[B, features]`;
    `BatchNorm2d` for conv maps). Train mode uses batch stats and updates running averages;
    eval mode uses the running averages, so `model.eval()` is mandatory. Needs a decent batch
    size (a train batch of 1 errors; use `drop_last=True` as a guard). Classic for CNNs.
  - `LayerNorm(features)`: statistics per **sample** over its features. No batch dependence,
    same in train and eval; standard in transformers / NLP.
  - Placement: `Linear -> Norm -> ReLU` is the common order; not on the output layer
    (logits go straight to the loss). Mainly helps optimisation, only mildly regularises: it
    does not replace weight decay / dropout against overfitting.
- Define layers in `__init__` (so `model.parameters()` sees them) and wire them in
  `forward`.
- An MLP ignores 2D structure and plateaus earlier than a small CNN.
- Do not add defensive dtype/shape fix-ups in `forward` that the dataset already
  guarantees; they hide mistakes.
- Sanity-check a model by feeding one real batch and checking the output shape.
