"""The model: a small MLP (multi-layer perceptron) for 64x64 grayscale character images."""

import torch
from torchvision import models


class MyLinearModel(torch.nn.Module):
    """Flatten -> Linear -> ReLU -> Dropout -> Linear.

    Input `[B, 1, 64, 64]`, output `[B, 15]` raw scores (logits). No softmax at the end:
    `CrossEntropyLoss` applies it internally, and applying it twice silently hurts
    training.

    Sizes are constructor arguments (not hardcoded) so they can be tuned:
    - `input_size`: the flattened image, 64 * 64 = 4096. The first Linear must match it.
    - `hidden_size`: width of the hidden layer; a hyperparameter.
    - `output_size`: number of classes (15).
    - `dropout`: probability of zeroing a hidden unit; 0 disables it. It only acts in
      `model.train()` mode and is switched off by `model.eval()`.
    """

    def __init__(
        self,
        input_size: int = 64 * 64,
        hidden_size: int = 128,
        output_size: int = 15,
        dropout=0,
    ):
        super().__init__()

        # Layers are defined here (not in forward) so `model.parameters()` can see them
        # and the optimizer can update them.
        self.model = torch.nn.Sequential(
            torch.nn.Linear(input_size, hidden_size),
            # Non-linearity: two stacked Linear layers without it collapse into one.
            torch.nn.ReLU(),
            # Regularization against overfitting; placed after the activation.
            torch.nn.Dropout(dropout),
            # No activation here: the loss expects raw logits.
            torch.nn.Linear(hidden_size, output_size),
        )

    def forward(self, x):
        # `start_dim=1` keeps the batch dimension: `[B, 1, 64, 64]` -> `[B, 4096]`.
        # (An MLP ignores the 2D structure of the image; a CNN would not flatten here.)
        x = torch.flatten(x, start_dim=1)
        return self.model(x)


def block(in_ch, out_ch):
    return torch.nn.Sequential(
        torch.nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        torch.nn.BatchNorm2d(out_ch),
        torch.nn.ReLU(),
        torch.nn.MaxPool2d(2),
    )


class MyCNNModel(torch.nn.Module):
    def __init__(
        self,
        image_size: int = 64,
        hidden_size: int = 128,
        output_size: int = 15,
        dropout=0,
    ):
        super().__init__()
        features = torch.nn.Sequential(block(1, 16), block(16, 32), block(32, 64))
        self.classifier_input_size = image_size // 2 // 2 // 2
        classifier = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(
                self.classifier_input_size * self.classifier_input_size * 64,
                hidden_size,
            ),
            torch.nn.ReLU(),
            # Regularization against overfitting; placed after the activation.
            torch.nn.Dropout(dropout),
            # No activation here: the loss expects raw logits.
            torch.nn.Linear(hidden_size, output_size),
        )
        self.model = torch.nn.Sequential(features, classifier)

    def forward(self, x):

        return self.model(x)


class MyResNetModel(torch.nn.Module):
    """Pretrained ResNet-18 backbone + a new classification head, for fine-tuning.

    Same contract as the other models: input `[B, 1, 64, 64]` in 0..1, output `[B, 15]`
    logits. The ResNet expects 3-channel ImageNet-normalized images, so `forward` repeats
    the grayscale channel 3 times and normalizes with the ImageNet mean/std. The original
    1000-class `fc` layer is dropped and replaced by a head with the same shape as the
    CNN's. All layers are trainable (fine-tuning); use a small `lr` (about 1e-4 to 1e-3)
    so the pretrained weights are adjusted gently and not destroyed.

    `pretrained=False` gives the same architecture with random weights, which is useful to
    measure how much the pretraining helps.
    """

    def __init__(
        self,
        hidden_size: int = 128,
        output_size: int = 15,
        dropout=0,
        pretrained: bool = True,
    ):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        resnet = models.resnet18(weights=weights)
        # Every child except the last one (`fc`): `[B, 3, H, W]` -> `[B, 512, 1, 1]`.
        self.backbone = torch.nn.Sequential(*list(resnet.children())[:-1])
        self.head = torch.nn.Sequential(
            torch.nn.Flatten(),
            # `fc.in_features` = channels of the last stage (512 for ResNet-18/34, 2048 for
            # ResNet-50), read from the model instead of hardcoded.
            torch.nn.Linear(resnet.fc.in_features, hidden_size),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_size, output_size),
        )
        # Buffers: saved and moved with the model (`.to(device)`) but never trained.
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, x):
        x = x.expand(-1, 3, -1, -1)  # grayscale `[B, 1, H, W]` -> `[B, 3, H, W]`
        x = (x - self.mean) / self.std
        return self.head(self.backbone(x))


MODELS = {"mlp": MyLinearModel, "cnn": MyCNNModel, "resnet": MyResNetModel}


def build_model(name, **kwargs):
    return MODELS[name](**kwargs)
