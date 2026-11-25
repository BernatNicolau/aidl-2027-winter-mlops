# Hyperparameter tuning (Ray Tune)

## Defining the search space

- The search space is the `config` dict passed to Ray. Fixed values stay plain (paths, seed,
  epochs); tunable ones become sampling functions from `ray.tune`. Ray calls the trainable
  (`train_model(config)`) once per trial with every `tune.*` entry replaced by one sampled
  value, so the training code does not change.
- Sampling functions:
  - `tune.choice([...])`: one value from a list (`hidden_size`, `batch_size`).
  - `tune.loguniform(low, high)`: uniform on a log scale; use for `lr` and `weight_decay`
    (values span orders of magnitude, so plain `uniform` would rarely try the small ones).
  - `tune.uniform(low, high)`: plain uniform (e.g. dropout probability).
  - `tune.randint(low, high)`: random integer.
  - `tune.grid_search([...])`: every value (grids multiply); expensive for many values.
- `num_samples` = number of trials. With sampling functions each trial draws one random
  combination. Random search with a few trials usually beats a coarse grid. With
  `grid_search`, `num_samples` repeats the whole grid.
- `metric="val_loss"`, `mode="min"` tell Ray what to optimise; the trainable must report
  that key (return `{"val_loss": ...}` at the end, or `tune.report({...})` per epoch in
  Ray 2.x, which also allows early stopping of bad trials with a scheduler).

## Gotchas

- **Spaces in the project path break Ray.** The raylet starts workers through `bash` without
  quoting the Python path, so `.../Deep Learning Postgraduate/.../.venv/bin/python` fails with
  `bash: /Users/.../Deep: No such file or directory`; workers die and trials stay `PENDING`
  forever (symptom: no `result.json` under `~/ray_results/<run>/<trial>/`). Fix: keep project
  paths free of spaces (move the repo, then `rm -rf .venv && uv sync`), or run through a
  symlink without spaces. Smoke-test a 2-trial / 2-epoch run first.
- **Custom resources must be declared.** `resources_per_trial={"mps": 1}` is never
  schedulable: the cluster only has `CPU`, `GPU` (Ray detects the Apple GPU as `GPU: 1`) and
  `accelerator_type:...`, and custom ones need `ray.init(resources={...})`. Request only
  `cpu`/`gpu`; torch picks `mps` inside the trial anyway.
- A too-short `epochs` budget biases the search towards large learning rates (small-`lr`
  trials have not converged yet); use enough epochs and more than a handful of trials. Seed
  the data split (same val set for every trial) and ideally the model init, otherwise small
  `val_loss` differences are noise.
- Do not copy-paste the train/eval functions into the Ray script: import them from the
  training module (guarded by `if __name__ == "__main__"`), so a fix lives in one place.
- `tune.run` is the legacy API (still works in Ray 2.x); `tune.Tuner` is the current one.
- After the search, retrain the best config and evaluate the test set once.

- Each trial runs in its own working directory: use absolute paths (`Path(__file__).parent`),
  never relative ones.
- Cost = `num_samples` x `epochs` x time per epoch. Smoke-test with 2-3 trials and a few
  epochs before scaling up. Change one search dimension at a time at first.
- Reporting only the **last-epoch** val loss penalises configs that overfit in long runs;
  report the best (lowest) val loss over epochs, or report every epoch. See
  [dl-06-overfitting-and-regularization](dl-06-overfitting-and-regularization.md).
- `resources_per_trial={"gpu": 1}` only matters for CUDA. On a Mac the `device` selection
  inside the trial still uses `mps`, shared by concurrent trials.
- Reading the status line (`Logical resource usage: 5.0/10 CPUs, 0/1 GPUs`): these are
  Ray's **reservations** for scheduling, not real usage. `0/1 GPUs` only means the trials
  reserved no GPU (the code requests `gpu: 1` only on CUDA); PyTorch still uses `mps`
  inside each trial. Verify with `print(next(model.parameters()).device)`.
- Parallelism = `total CPUs / cpu per trial`: 5 trials at 1 CPU each all run at once and share
  the one Apple GPU (each slower). Raise `cpu` per trial to run fewer trials concurrently.
  With `num_workers=0` the JPG decoding of every trial competes for the CPUs.
- Per-epoch `print`s from parallel trials interleave; fine for debugging.
- The search ranks trials by validation score; the test set is evaluated once, for the best
  config only (see [dl-05-train-eval-split](dl-05-train-eval-split.md)).
