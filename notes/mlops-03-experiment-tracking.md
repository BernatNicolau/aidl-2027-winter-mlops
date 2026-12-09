# Experiment tracking and TensorBoard

## Why

- Printing the loss to the terminal loses the history and cannot compare runs. Experiment
  tracking records the metrics (and the config) of every run so curves can be plotted,
  overlaid and found again later: which `lr`, which model, which seed gave which val curve.
- TensorBoard is the standard viewer that ships with the PyTorch/TensorFlow ecosystem.
  Heavier tools (Weights & Biases, MLflow) add a hosted server, run tables, artifact and model
  storage and sharing; the logging idea is the same.

## TensorBoard with PyTorch

- Package: `tensorboard` (in `pyproject.toml`; add to the session `requirements.txt` too).
  Writer: `torch.utils.tensorboard.SummaryWriter`.

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter(log_dir="runs/cnn_lr1e-3")     # one folder per run
for epoch in range(epochs):
    ...
    writer.add_scalar("loss/train", loss_train, epoch)
    writer.add_scalar("loss/val", loss_val, epoch)
    writer.add_scalar("acc/val", float(acc_val), epoch)
writer.close()
```

- View: `tensorboard --logdir runs` and open `http://localhost:6006`. Each subfolder of
  `--logdir` is a run; tags such as `loss/train` and `loss/val` are grouped under `loss`, and
  runs are overlaid on the same chart, so name the folder after what differs (model, `lr`,
  seed).
- Where it enters session 2: in `train_model`, after the train and validation passes of each
  epoch, replacing the `print`s. Create the writer once before the epoch loop (like the
  optimizer), `close()` it at the end. Log the epoch's values; the step argument is the epoch
  number.
- Also available: `add_hparams` (config vs final metric table), `add_histogram` (weights and
  gradients, helps spot dead ReLUs / exploding values), `add_image` (sample inputs),
  `add_graph` (model structure), the learning rate per epoch (useful with a scheduler).
- Add `runs/` to `.gitignore`: event files are generated output, not source.
- Cast values to plain floats (`float(...)`): `accuracy` returns a numpy float.

## With Ray Tune

- Ray Tune writes TensorBoard event files for every trial under `~/ray_results/<run>/`
  (view with `tensorboard --logdir ~/ray_results`), but only for metrics a trial **reports**.
  A trainable that only `return`s one final `{"val_loss": ...}` yields a single point per
  trial; report every epoch (`tune.report({...})`) to get curves per trial.
- Related: the best-checkpoint pattern in [mlops-02-model-checkpointing](mlops-02-model-checkpointing.md),
  the search in [mlops-01-hyperparameter-tuning](mlops-01-hyperparameter-tuning.md).
