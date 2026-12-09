# Model checkpointing and selecting the final model

## Best-checkpoint pattern

- Do not pick the epoch by eye from the printed curve (val loss is noisy: session 2's CNN went
  0.117 -> 0.173 -> 0.241 -> 0.122 over epochs 6-9, and the best val loss was at epoch 12,
  not at epoch 6). After each epoch's validation pass, compare with the best value so far and
  save only when it improves:

```python
best_val_loss = float("inf")
for epoch in range(epochs):
    ...
    if loss_val < best_val_loss:
        best_val_loss = loss_val
        torch.save(model.state_dict(), "checkpoints/best.pt")
```

- The file is then the best epoch whenever the run ends. `train_model` should return (or
  reload) that best model, not the last-epoch one.
- Optional: **early stopping** = stop after `patience` epochs without improvement.
- Pick the selection metric in advance: val loss (smoother, the usual choice) or val accuracy
  (the real goal). Differences smaller than sampling noise are meaningless: the standard error
  of an accuracy on `n` samples is `sqrt(p(1-p)/n)`, about 0.4 points for `p=0.97, n=2250`.

## Saving and loading

- Save `model.state_dict()` (weights only), not the whole pickled model: it survives code
  moves and renames. Load by building the same architecture first, then
  `model.load_state_dict(torch.load(path, map_location=device))`; so keep the config
  (`model` name, `hidden_size`, ...) with the weights (a dict with `config` and
  `state_dict`, or a JSON file next to it). Call `model.eval()` before inference.
- Add `checkpoints/` to `.gitignore`: weights files are large and change often. Share them via
  an artifact store / model registry, not git.
- In a Ray search every trial runs in its own working directory, so each trial's checkpoint
  lands in its own folder (Ray also has its own checkpoint API for this).

## Honest evaluation

- Choosing the checkpoint (or hyperparameters) with the validation set makes the validation
  score slightly optimistic. Evaluate the chosen checkpoint on the **test set once**; that is
  the number to report (see [dl-05-train-eval-split](dl-05-train-eval-split.md)).
- A noisy val curve late in training usually means the learning rate is still high; a
  scheduler (`ReduceLROnPlateau`, cosine decay) lowers it over time and smooths the curve
  (see [dl-04-training-loop](dl-04-training-loop.md)).
