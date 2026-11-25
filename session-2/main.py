from pathlib import Path

import torch
from dataset import get_dataloaders
from model import MyModel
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

    my_model = MyModel(hidden_size=config["hidden_size"]).to(device)
    train_loader, val_loader, test_loader = get_dataloaders(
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
        print(f"Val loss: {loss_val}, Val acc: {acc_val}")
        print()

    return my_model


if __name__ == "__main__":
    DATA_DIR = Path(__file__).parent / "data"
    config = {
        "images_path": DATA_DIR / "data" / "data",
        "labels_path": DATA_DIR / "chinese_mnist.csv",
        "epochs": 40,
        "hidden_size": 128 * 4,
        "lr": 0.01,
        "batch_size": 64,
        "seed": 23,
        "weight_decay": 1e-4,
    }

    train_model(config)
