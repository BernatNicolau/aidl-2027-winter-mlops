"""The model: a small MLP (multi-layer perceptron) for 64x64 grayscale character images."""

import torch


class MyModel(torch.nn.Module):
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
