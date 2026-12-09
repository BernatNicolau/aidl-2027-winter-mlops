"""Hyperparameter search with Ray Tune (run: `python main_hyperparam_optimize.py`).

Ray runs `train_model` many times (one "trial" each) with different hyperparameters drawn
from a search space, and keeps the trial with the lowest validation loss.

The training/evaluation epoch functions live in `main.py` and are imported here, so a fix
to the loop only has to be made in one place.
"""

from pathlib import Path

import torch
from dataset import get_dataloaders
from main import device, eval_single_epoch, train_single_epoch
from model import build_model
from ray import tune


def train_model(config):
    """One Ray trial: train with the sampled `config`, reporting metrics every epoch."""
    # Ray will populate the "config" dictionary automatically,
    # according to the defined search space.
    # By the time this runs, every `tune.*` entry has been replaced by one sampled value
    # (e.g. `config["lr"]` is a plain float), so the code is the same as in main.py.

    # Both models share `hidden_size` and `dropout` (see the model contract in model.py).
    my_model = build_model(
        config["model"], hidden_size=config["hidden_size"], dropout=config["dropout"]
    ).to(device)
    # The test loader is discarded (`_`): the search must only look at validation data.
    train_loader, val_loader, _ = get_dataloaders(
        images_path=config["images_path"],
        labels_path=config["labels_path"],
        batch_size=config["batch_size"],
        seed=config["seed"],  # fixed: every trial is scored on the same validation set
    )
    optim = torch.optim.Adam(
        my_model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    loss_fn = torch.nn.CrossEntropyLoss()

    for _ in range(config["epochs"]):
        loss_train, acc_train = train_single_epoch(
            train_loader, my_model, loss_fn, optim
        )
        loss_val, acc_val = eval_single_epoch(val_loader, my_model, loss_fn)

        # Report every epoch (not just a final return): Ray keeps the whole history, so
        # the search can rank trials by their BEST epoch, and TensorBoard gets one curve
        # per trial. `accuracy` returns numpy floats; convert to plain floats for Ray.
        tune.report(
            {
                "train_loss": loss_train,
                "train_acc": float(acc_train),
                "val_loss": loss_val,
                "val_acc": float(acc_val),
            }
        )


if __name__ == "__main__":
    # Absolute path: Ray runs each trial in its own working directory, so relative paths
    # would break. (Also: Ray cannot start workers if the project path contains spaces.)
    DATA_DIR = Path(__file__).parent / "data"

    analysis = tune.run(
        train_model,
        metric="val_loss",  # a key reported with `tune.report`
        mode="min",  # lower is better
        num_samples=10,  # number of trials; each draws one random combination
        resources_per_trial={
            # CPUs reserved per trial; total CPUs / this = trials running at once (here
            # 10 / 2 = 5). They share one GPU, so fewer parallel trials = faster each.
            "cpu": 2,
            "gpu": 1 if torch.cuda.is_available() else 0,  # CUDA only (not mps)
        },
        # Plain values stay fixed in every trial; `tune.*` entries are the search space.
        config={
            "images_path": DATA_DIR / "data" / "data",
            "labels_path": DATA_DIR / "chinese_mnist.csv",
            "epochs": 10,
            "seed": 23,
            # To compare both architectures use: tune.choice(["mlp", "cnn"]).
            "model": "cnn",
            "hidden_size": tune.choice([128, 256, 512]),  # pick one of these
            # The CNN collapses to chance at lr=0.01 (dead ReLUs), so the range stops
            # at 3e-3 to avoid wasting trials. Sampled on a log scale.
            "lr": tune.loguniform(1e-4, 3e-3),
            "weight_decay": tune.loguniform(1e-6, 1e-3),
            "batch_size": tune.choice([32, 64, 128]),
            "dropout": tune.uniform(0.0, 0.5),
        },
    )

    # scope="all": rank each trial by its best value over all epochs (the default, "last",
    # would punish a trial that overfits late in training).
    best_trial = analysis.get_best_trial(metric="val_loss", mode="min", scope="all")
    print("Best hyperparameters found were: ", best_trial.config)
    print(
        "Best val loss:",
        best_trial.metric_analysis["val_loss"]["min"],
        "| best val acc:",
        best_trial.metric_analysis["val_acc"]["max"],
    )
