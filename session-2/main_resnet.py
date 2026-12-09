"""Fine-tune a pretrained ResNet-18 on Chinese MNIST (run: `python main_resnet.py`).

Fine-tuning = start from weights already trained on ImageNet and keep training them on our
data. Three things matter:
- a small learning rate for the pretrained backbone, so its weights are adjusted gently and
  not overwritten;
- a larger learning rate for the new head, which starts from random weights
  (discriminative learning rates, done with optimizer parameter groups);
- few epochs: the pretrained features already encode edges, strokes and shapes.

`main.py` is not modified: the epoch functions are imported from it and only the optimizer
setup differs (two parameter groups).
"""

from pathlib import Path

import torch
from dataset import get_dataloaders
from main import device, eval_single_epoch, train_single_epoch
from model import build_model
from torch.utils.tensorboard import SummaryWriter


def train_model(config):
    """Fine-tune the ResNet with a different lr for backbone and head.
    `config` keys: images_path, labels_path, epochs, hidden_size, lr_backbone, lr_head,
    batch_size, seed, weight_decay, log_dir. Returns the model after the last epoch."""
    model = build_model("resnet", hidden_size=config["hidden_size"]).to(device)
    train_loader, val_loader, _ = get_dataloaders(
        images_path=config["images_path"],
        labels_path=config["labels_path"],
        batch_size=config["batch_size"],
        seed=config["seed"],
    )
    # One group per part of the model; each group has its own lr.
    optim = torch.optim.Adam(
        [
            {"params": model.backbone.parameters(), "lr": config["lr_backbone"]},
            {"params": model.head.parameters(), "lr": config["lr_head"]},
        ],
        weight_decay=config["weight_decay"],
    )
    loss_fn = torch.nn.CrossEntropyLoss()
    writer = SummaryWriter(log_dir=config["log_dir"])

    for epoch in range(config["epochs"]):
        loss_train, acc_train = train_single_epoch(train_loader, model, loss_fn, optim)
        loss_val, acc_val = eval_single_epoch(val_loader, model, loss_fn)

        print(f"Epoch {epoch + 1}")
        print(f"Train loss: {loss_train}, Train acc: {acc_train}")
        print(f"Val loss: {loss_val}, Val acc: {acc_val}")
        print()

        writer.add_scalar("loss/train", loss_train, epoch)
        writer.add_scalar("loss/val", loss_val, epoch)
        writer.add_scalar("acc/val", acc_val, epoch)
    writer.close()

    return model


if __name__ == "__main__":
    DATA_DIR = Path(__file__).parent / "data"
    config = {
        "images_path": DATA_DIR / "data" / "data",
        "labels_path": DATA_DIR / "chinese_mnist.csv",
        "epochs": 5,
        "hidden_size": 128,  # width of the new classification head
        "lr_backbone": 1e-4,  # pretrained: small steps
        "lr_head": 1e-3,  # random init: can move faster
        "batch_size": 64,
        "seed": 23,  # same split as the other models, so results are comparable
        "weight_decay": 1e-4,
        "log_dir": "runs/resnet18_finetune_disc",
    }

    train_model(config)
