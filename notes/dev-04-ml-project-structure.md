# Structuring an ML training project (industry standard)

## Separation of concerns

| Piece | Where | Notes |
|---|---|---|
| `Dataset` class, transforms | `dataset.py` / `data.py` | knows how to read one sample |
| Loader factory | same data module: `get_dataloaders(config)` | builds the dataset, splits it, returns `train_loader`, `val_loader` (and `test_loader`) |
| Model | `model.py` | `nn.Module`, sizes as constructor arguments |
| Train / eval functions | `train.py` / `main.py` | `train_one_epoch`, `evaluate`, and a `train_model(config)` that wires everything |
| Entry point | `if __name__ == "__main__":` or a CLI | reads the config and calls `train_model` |
| Config | dict / dataclass / YAML / `argparse` (Hydra in bigger projects) | no hardcoded hyperparameters or paths |

- A separate `dataloader.py` is not the convention: `DataLoader(...)` is one line. What is
  standard is a **factory function** in the data module, so the training code never knows how
  the data is split or shuffled.
- PyTorch Lightning formalises it as a `LightningDataModule` (`setup`, `train_dataloader`,
  `val_dataloader`, `test_dataloader`).
- Whatever the file layout, the order is: dataset -> split -> one loader per split.

## Passing configuration to the data module

- Information flows one way: `main` -> function arguments. The data module never imports
  `main` (it would be a circular import, since `main` imports the data module) and does not
  read a global config.
- Tunable values (`batch_size`, later `lr`, `hidden_size`) are **arguments**, passed from
  `config` by the caller; a hardcoded module-level `batch_size` cannot be varied by a search
  tool such as Ray.
- Fixed design choices (split ratios, seed) are **defaults** in the signature, and only go in
  `config` when you want to override them:

```python
def get_dataloaders(images_path, labels_path, batch_size=64,
                    val_ratio=0.15, test_ratio=0.15, seed=42): ...
```

## Train / validation / test

- Industry projects hold out a third set, **test**, used once at the end to report the final
  number. Validation is for tuning (hyperparameters, early stopping); if you tune on the test
  set it stops being an honest estimate.
- The course exercises only have train and validation; keep the distinction in mind.

## Reproducibility basics

- Seed the split (`generator=...manual_seed(...)`), and put every tunable value in the config
  so a run can be reproduced and a search tool can vary it.

## Choosing the model from the config (registry / factory)

- Goal: one `train_model(config)` that works for several models. Standard shape: the config
  holds the model **name as a string** (`"model": "cnn"`) and a small factory in the model
  module maps names to classes: `MODELS = {"mlp": MyLinearModel, "cnn": MyCNNModel}` and
  `build_model(name, **kwargs)`.
- Why a string, not the class object: a config should be plain data (printable, loggable,
  saved with the experiment results, writable to JSON/YAML or a CLI flag), and a hyperparameter
  search can sample it (`tune.choice(["mlp", "cnn"])`). Ray calls `train_model(config)` with a
  single argument, so passing the model as a second parameter does not fit a search (it would
  need `tune.with_parameters` / `functools.partial`).
- Models for the same task share a **contract**: same input (`[B, 1, 64, 64]`), same output
  (`[B, n_classes]` logits) and the same names for the hyperparameters they share
  (`hidden_size`, `output_size`, `dropout`). Arguments only one model needs
  (`input_size` for the MLP, `image_size` for the CNN) get defaults and are not passed by
  `train_model`; if a model really needs its own values, keep them in a nested dict
  (`config["model_kwargs"]`) and pass `**config["model_kwargs"]`.
- Pick one place for the choice (the config); do not also pass it as an extra function
  argument.

## Exercise vs standard

- Course skeletons are minimal and leave some decisions open (e.g. session 2 does not say where
  the `DataLoader`s are built). Where it is open, use the standard shape above; where the
  skeleton is explicit and differs, follow it to complete the exercise but say which one you
  are using.
