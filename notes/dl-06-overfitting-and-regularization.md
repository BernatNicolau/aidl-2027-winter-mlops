# Overfitting and regularization

## Recognising overfitting

- Train metrics keep improving while validation stops improving or gets worse. Example
  (session 2, MLP on Chinese MNIST, epoch 20): train loss 0.002 / acc 99.96%, val loss 1.00 /
  acc 83%. At epoch 3 the val loss was 0.66, so it rose while train loss kept falling.
- Val **loss** is the early warning, not only accuracy. Accuracy counts whether the top class
  is right; the loss also punishes confidence. A memorising model is very sure of everything,
  so each wrong prediction costs a lot: loss climbs while accuracy stays flat.
- Always log train and val loss (and accuracy) per epoch to see where the curves diverge.

## Remedies (cheapest first)

1. **Early stopping + keep the best checkpoint**: stop when val loss stops improving and
   keep the weights of the best epoch, not the last one.
2. **Weight decay** (L2): `torch.optim.Adam(params, lr=..., weight_decay=1e-4)`; one argument,
   a good hyperparameter to search.
3. **Dropout**: `nn.Dropout(p)` between layers; `p` is a hyperparameter. Needs
   `model.train()` / `model.eval()` to be correct.
4. **Smaller model** (`hidden_size`, fewer layers).
5. **Data augmentation** (small shifts, rotations): more varied training inputs.
6. **Lower learning rate** (Adam default is around `1e-3`).
7. **Right architecture**: an MLP on flattened images (4096 inputs) loses spatial structure
   and memorises easily; a CNN shares weights across positions and generalises much better.

## Reading a regularization experiment

- Example (session 2): `hidden_size` x4 + weight decay: train loss 0.002 -> 0.12, val loss
  1.00 -> 0.63, but val acc 0.830 -> 0.827. Weight decay reduced overconfidence (better loss,
  smaller train/val loss gap) without improving accuracy.
- Judge differences against sampling noise: the standard error of an accuracy on `n` samples
  is about `sqrt(p(1-p)/n)`; with 2250 val samples and `p=0.83` that is about 0.8 points, so
  0.830 vs 0.827 is the same result. Single-seed runs need differences bigger than that.
- Change one thing per run (or let the hyperparameter search vary them and compare
  trials); width and weight decay together are confounded (capacity up vs capacity limited).
- Compare best-epoch metrics, not only the last epoch.
- Prefer `AdamW` over `Adam(weight_decay=...)`: in Adam the decay is added to the gradient
  (L2) and interacts with the adaptive step size; AdamW decouples it.
- A plain MLP on raw pixels may plateau regardless of tuning; if it does, the limit is the
  architecture, not the hyperparameters.

## Interaction with model selection

- Picking the best epoch or best hyperparameters by validation score makes the val score
  slightly optimistic. That is why a **test set** is kept aside and used once at the end.
- In a hyperparameter search, reporting only the **last-epoch** val loss penalises long runs
  that overfit. Keep `epochs` small in the search, or report the best val loss over epochs.

See [dl-04-training-loop](dl-04-training-loop.md) and
[dl-05-train-eval-split](dl-05-train-eval-split.md).
