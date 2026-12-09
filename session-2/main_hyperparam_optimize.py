"""Hyperparameter search with Ray Tune (run: `python main_hyperparam_optimize.py`).

Ray runs `train_model` many times (one "trial" each) with different hyperparameters drawn
from a search space, and keeps the trial with the lowest validation loss.
"""

from pathlib import Path

import torch
from dataset import get_dataloaders
from model import MyModel
from ray import tune
from utils import accuracy

# Same device selection as in main.py. Ray only reserves CPUs/CUDA GPUs for scheduling;
# inside each trial, torch still uses `mps` on a Mac.
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


# `train_single_epoch` and `eval_single_epoch` are copies of the ones in main.py (the course
# skeleton duplicates them); see main.py for the explanation of each step. The standard
# way would be to import them from there so a fix lives in one place.
def train_single_epoch(loader, model, loss_fn, optim):
    total_loss = 0.0
    total_acc = 0.0
    model.train()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optim.zero_grad()
        logits = model(x)
        output = loss_fn(logits, y)
        output.backward()
        optim.step()

        total_loss += output.item() * x.size(0)
        total_acc += accuracy(logits, y) * x.size(0)
    n = len(loader.dataset)
    return total_loss / n, total_acc / n


@torch.no_grad()
def eval_single_epoch(loader, model, loss_fn):
    total_loss = 0.0
    total_acc = 0.0
    model.eval()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        output = loss_fn(logits, y)

        total_loss += output.item() * x.size(0)
        total_acc += accuracy(logits, y) * x.size(0)
    n = len(loader.dataset)
    return total_loss / n, total_acc / n


def train_model(config):
    """One Ray trial: train with the sampled `config` and report the validation loss."""
    # Ray will populate the "config" dictionary automatically,
    # according to the defined search space.
    # By the time this runs, every `tune.*` entry has been replaced by one sampled value
    # (e.g. `config["lr"]` is a plain float), so the code is the same as in main.py.

    my_model = MyModel(hidden_size=config["hidden_size"], dropout=config["dropout"]).to(
        device
    )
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

    for epoch in range(config["epochs"]):
        loss_train, acc_train = train_single_epoch(
            train_loader, my_model, loss_fn, optim
        )
        loss_val, acc_val = eval_single_epoch(val_loader, my_model, loss_fn)

        print(f"Epoch {epoch + 1}")
        print(f"Train loss: {loss_train}, Train acc: {acc_train}")
        print(f"Val loss: {loss_val}, Eval acc: {acc_val}")
        print()

    # Ray ranks trials by this key (`metric="val_loss"` below). It is the LAST epoch's
    # value: a config that overfits late is penalized; reporting the best epoch or every
    # epoch (`tune.report`) would be more robust.
    return {"val_loss": loss_val}


if __name__ == "__main__":
    # Absolute path: Ray runs each trial in its own working directory, so relative paths
    # would break. (Also: Ray cannot start workers if the project path contains spaces.)
    DATA_DIR = Path(__file__).parent / "data"

    analysis = tune.run(
        train_model,
        metric="val_loss",  # the key returned by train_model
        mode="min",  # lower is better
        num_samples=5,  # number of trials; each draws one random combination
        resources_per_trial={
            "cpu": 1,  # CPUs reserved per trial; total CPUs / this = trials in parallel
            "gpu": 1 if torch.cuda.is_available() else 0,  # CUDA only (not mps)
        },
        # Plain values stay fixed in every trial; `tune.*` entries are the search space.
        config={
            "images_path": DATA_DIR / "data" / "data",
            "labels_path": DATA_DIR / "chinese_mnist.csv",
            "epochs": 10,
            "hidden_size": tune.choice([128, 256, 512]),  # pick one of these
            "lr": tune.loguniform(1e-4, 1e-2),  # sample on a log scale
            "weight_decay": tune.loguniform(1e-6, 1e-3),
            "batch_size": tune.choice([32, 64, 128]),
            "dropout": tune.uniform(0.0, 0.5),
        },
    )

    print("Best hyperparameters found were: ", analysis.best_config)
