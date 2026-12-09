"""Train the MLP once with the hyperparameters in `config` (run: `python main.py`).

`main_hyperparam_optimize.py` reuses the same pieces to search for good hyperparameters.
"""

from pathlib import Path

import torch
from dataset import get_dataloaders
from model import build_model
from torch.utils.tensorboard import SummaryWriter
from utils import accuracy

# Pick the fastest available backend: NVIDIA GPU (cuda), Apple GPU (mps) or CPU. The model
# and every batch must live on this same device, or PyTorch raises a device-mismatch error.
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


def train_single_epoch(loader, model, loss_fn, optim):
    """One pass over the training loader. Returns (mean loss, mean accuracy) per sample.

    Everything the loop needs is passed in, so the function works for any model. The
    model is updated in place, so it is not returned.
    """
    total_loss = 0.0
    total_acc = 0.0
    model.train()  # training mode (enables dropout; batch norm would use batch stats)
    for x, y in loader:
        # The DataLoader builds batches on the CPU (it reads JPGs), the model is on
        # `device`: move each batch, labels too (the loss compares logits and labels).
        x, y = x.to(device), y.to(device)
        # The five steps of every training iteration:
        optim.zero_grad()  # 1. clear old gradients (they accumulate otherwise)
        logits = model(x)  # 2. forward pass -> raw scores `[B, 15]`
        output = loss_fn(logits, y)  # 3. loss; argument order is (logits, labels)
        output.backward()  # 4. gradients (backpropagation)
        optim.step()  # 5. update the weights

        # `loss_fn` returns the batch MEAN; multiply by the batch size to get the batch
        # SUM. `.item()` gives a plain float (keeping the tensor would keep the whole
        # autograd graph alive in memory). `accuracy` already returns a number.
        total_loss += output.item() * x.size(0)
        total_acc += accuracy(logits, y) * x.size(0)
    # Divide by the number of SAMPLES (not batches) to get a per-sample mean. This weights
    # the smaller last batch correctly.
    n = len(loader.dataset)
    return total_loss / n, total_acc / n


@torch.no_grad()  # no autograd graph in evaluation: less memory and faster
def eval_single_epoch(loader, model, loss_fn):
    """One pass over a validation/test loader. Returns (mean loss, mean accuracy).

    Same as `train_single_epoch` but without an optimizer: no gradients, no weight update.
    """
    total_loss = 0.0
    total_acc = 0.0
    model.eval()  # evaluation mode (switches dropout off)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        output = loss_fn(logits, y)

        total_loss += output.item() * x.size(0)
        total_acc += accuracy(logits, y) * x.size(0)
    n = len(loader.dataset)
    return total_loss / n, total_acc / n


def train_model(config):
    """Full training run. `config` keys: images_path, labels_path, epochs, hidden_size,
    lr, batch_size, seed, weight_decay. Returns the model after the last epoch."""
    # The model is moved to the device once (in place); batches are moved every step.

    my_model = build_model(config["model"], hidden_size=config["hidden_size"]).to(
        device
    )
    # The test loader is not used here: it is kept for one final evaluation of the best
    # configuration, never for choosing hyperparameters.
    train_loader, val_loader, test_loader = get_dataloaders(
        images_path=config["images_path"],
        labels_path=config["labels_path"],
        batch_size=config["batch_size"],
        seed=config["seed"],
    )
    # Created once, outside the epoch loop: re-creating the optimizer every epoch would
    # reset its internal state (Adam keeps running averages of the gradients).
    # `weight_decay` is L2 regularization against overfitting; `lr` is the step size.
    optim = torch.optim.Adam(
        my_model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    # Multi-class classification: takes raw logits and long labels (applies softmax inside).
    loss_fn = torch.nn.CrossEntropyLoss()

    writer = SummaryWriter(log_dir=config["log_dir"])

    for epoch in range(config["epochs"]):
        loss_train, acc_train = train_single_epoch(
            train_loader, my_model, loss_fn, optim
        )
        loss_val, acc_val = eval_single_epoch(val_loader, my_model, loss_fn)

        # Log both every epoch: train loss falling while val loss rises means overfitting.
        print(f"Epoch {epoch + 1}")
        print(f"Train loss: {loss_train}, Train acc: {acc_train}")
        print(f"Val loss: {loss_val}, Val acc: {acc_val}")
        print()

        writer.add_scalar("loss/train", loss_train, epoch)
        writer.add_scalar("loss/val", loss_val, epoch)
        writer.add_scalar("acc/val", acc_val, epoch)
    writer.close()

    return my_model


if __name__ == "__main__":
    # Absolute path built from this file's location, so it works from any directory
    # (a relative "data/..." would depend on where the script is launched from).
    DATA_DIR = Path(__file__).parent / "data"
    # All tunable values live in one place; the functions above receive them as arguments.
    config = {
        "images_path": DATA_DIR / "data" / "data",
        "labels_path": DATA_DIR / "chinese_mnist.csv",
        "epochs": 40,
        "hidden_size": 128 * 4,
        "lr": 1e-2,
        "batch_size": 64,
        "seed": 23,  # fixes the train/val/test split
        "weight_decay": 1e-4,
        "model": "cnn",
        "log_dir": "runs/cnn_lr1e-2",
    }

    train_model(config)
