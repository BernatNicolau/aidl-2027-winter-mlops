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

## Preparing the search (checklist used in session 2)

1. The trainable must build the model from the config (`build_model(config["model"], ...)`);
   a stale import of a renamed class makes every trial fail.
2. Report metrics **per epoch** with `tune.report({"val_loss": ..., "val_acc": ...})` (curves
   per trial in TensorBoard; also needed by early-stopping schedulers such as
   `ASHAScheduler`, which stop bad trials early).
3. Make the search range match what you learnt: the CNN collapses at `lr=0.01`, so use
   roughly `loguniform(1e-4, 3e-3)` for it instead of wasting trials on dead runs. Search
   the model type only if both models are worth comparing (`tune.choice(["mlp", "cnn"])`).
4. Budget: trials x epochs x seconds per epoch (CNN about 4 s/epoch on `mps`); 10-15 epochs
   and 10-20 trials is a few minutes.
5. After the search: take `analysis.best_config`, retrain it with best-checkpoint saving and
   evaluate the test set **once**.

## Architecture hyperparameters: search them or iterate by hand?

- The structure of a network (number of blocks, channel widths, kernel size, norm type,
  pooling, head size, dropout) can be made a hyperparameter like `lr`: take it as a constructor
  argument (`channels=(16, 32, 64)` or `n_blocks` + `base_channels`, derive the head's input
  size from `image_size // 2**n_blocks` or measure it with a dummy forward) and put a
  `tune.choice(...)` in the config. Fully automated search over structures is **neural
  architecture search (NAS)**: research / large-budget territory.
- Typical industry practice, in order:
  1. For images, start from a known-good architecture, usually a **pretrained** backbone
     (ResNet / EfficientNet, fine-tuned), instead of designing blocks. Scaling rules (width,
     depth, resolution together) replace manual design.
  2. When designing by hand: baseline first, then change **one thing at a time** (ablations:
     add BatchNorm, add a block, widen) and compare on the same split and seed. This is
     trial and error guided by knowledge, and it is what you do first.
  3. With the structure sane, search the cheap and sensitive hyperparameters: `lr` (usually
     the most important), `weight_decay`, `batch_size`, `dropout`, head width.
  4. If the budget allows, add a few architecture dimensions (depth, base width) to the
     search; they are costlier (they change compute) and interact with each other.
- As dimensions grow, prefer smarter search than random/grid: Bayesian optimisation (Optuna
  via Ray's `OptunaSearch`) and early-stopping schedulers (`ASHAScheduler` / HyperBand) that
  cut bad trials after a few epochs.
- In production the target is rarely accuracy alone: compare parameter count, latency and
  memory too (a slightly less accurate but much smaller model often wins).

## Reporting per epoch and ranking by the best epoch

- Inside the trainable call `tune.report({...})` once per epoch (Ray 2.x signature takes a
  dict; convert numpy values with `float(...)`). Ray keeps the whole history of each trial.
- `tune.run(..., metric="val_loss", mode="min")` plus `analysis.best_config` ranks by the
  **last** reported value (`scope="last"`), which punishes a trial that overfits late. Use
  `analysis.get_best_trial(metric="val_loss", mode="min", scope="all")`: `scope="all"` ranks
  by the best value over all epochs. `best_trial.config` is the config and
  `best_trial.metric_analysis["val_loss"]["min"]` / `["val_acc"]["max"]` give the best epoch's
  values.
- Reuse, not copy: the search script imports `train_single_epoch`, `eval_single_epoch` and
  `device` from `main.py` (`from main import ...`; `main.py` is guarded by
  `if __name__ == "__main__"`) and builds the model with `build_model(config["model"], ...)`.
- `resources_per_trial={"cpu": 2}` on a 10-core machine means 5 trials at once; trials share
  the one Apple GPU, so fewer parallel trials can finish faster than 10 at 1 CPU each.

## Gotchas

- **Spaces in the project path break Ray.** The raylet starts workers through `bash` without
  quoting the Python path, so `.../Deep Learning Postgraduate/.../.venv/bin/python` fails with
  `bash: /Users/.../Deep: No such file or directory`; workers die and trials stay `PENDING`
  forever (symptom: no `result.json` under `~/ray_results/<run>/<trial>/`). Fix: keep project
  paths free of spaces (move the repo, then `rm -rf .venv && uv sync`), or run through a
  symlink without spaces. Smoke-test a 2-trial / 2-epoch run first.
- Running without moving the repo: create a space-free symlink and run through it, e.g.
  `ln -s "<repo path with spaces>" ~/mlops` then `cd ~/mlops/session-2 &&
  ~/mlops/.venv/bin/python main_hyperparam_optimize.py` (the interpreter path Ray sees must
  have no spaces). Trial results are written to `~/ray_results/`; view them with
  `tensorboard --logdir ~/ray_results`.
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
