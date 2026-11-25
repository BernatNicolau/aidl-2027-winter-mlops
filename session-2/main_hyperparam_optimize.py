from pathlib import Path

import torch
from dataset import get_dataloaders
from model import MyModel
from ray import tune
from utils import accuracy

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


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
    # Ray will populate the "config" dictionary automatically,
    # according to the defined search space.

    my_model = MyModel(hidden_size=config["hidden_size"], dropout=config["dropout"]).to(
        device
    )
    train_loader, val_loader, _ = get_dataloaders(
        images_path=config["images_path"],
        labels_path=config["labels_path"],
        batch_size=config["batch_size"],
        seed=config["seed"],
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

    return {"val_loss": loss_val}


if __name__ == "__main__":
    DATA_DIR = Path(__file__).parent / "data"

    analysis = tune.run(
        train_model,
        metric="val_loss",
        mode="min",
        num_samples=5,
        resources_per_trial={
            "cpu": 1,
            "gpu": 1 if torch.cuda.is_available() else 0,
        },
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
