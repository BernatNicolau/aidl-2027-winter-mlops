# Comments and docstrings

## What goes where

- **Docstring** (`"""..."""` right under `def` / `class` / at the top of a module): what the
  thing is *for* and its contract: arguments, shapes, dtypes, return value, side effects. It
  is what `help()` and the editor hover show, so it is the first place to look later.
  Module docstring: one line on the file's job plus any convention it follows.
- **Comment** (`# ...`): *why*, never *what*. `x = x.to(device)  # move x to device` adds
  nothing; `# the DataLoader builds batches on the CPU, the model is on the GPU` does.
- Good targets for a comment: a non-obvious choice (why `- 1` on the label, why `/ 255`),
  an ordering constraint (split before loading), a gotcha that cost time (positional
  `shuffle`, mean vs sum in the epoch loss), a unit/shape/dtype that is not visible, a
  workaround and why it is needed.
- Keep comments true: a comment that disagrees with the code is worse than none. Update it
  in the same change as the code; delete comments that restate a renamed, now-obvious line.
- Prefer a clear name over a comment (`train_loader` over `dl1`); prefer a function over a
  commented block.

## Conventions

- Docstring style is a team choice (Google, NumPy, reST). Used here: short imperative first
  line, then details; no need to repeat the type hints in the text.
- Document shapes and dtypes for tensors (`[B, 1, 64, 64]` float32): the most useful
  information in ML code and invisible in the source.
- `TODO` / `FIXME` comments should say what and why; remove them when done.
- Do not leave commented-out code; version control remembers it (see
  [dev-02-git-fork-workflow](dev-02-git-fork-workflow.md)).
- Do not duplicate documentation: if two files hold the same function, comment one and
  point the other to it (as `main_hyperparam_optimize.py` does for `main.py`).
- Comments never change behaviour, so `ruff format --check` and a run should be identical
  before and after adding them: re-run to prove it.

Applied to session 2: [session-2](session-2.md), files `dataset.py`, `model.py`, `main.py`,
`main_hyperparam_optimize.py`, `utils.py`.
