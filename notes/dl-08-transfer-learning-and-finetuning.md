# Transfer learning and fine-tuning (pretrained ResNet)

## Idea and vocabulary

- **Transfer learning**: start from a network already trained on a large dataset (ImageNet,
  1.2M images) and reuse what it learnt (edges, strokes, textures, shapes) on your task.
- **Fine-tuning**: keep training *all* the pretrained weights on your data, with a small
  learning rate. **Feature extraction**: freeze the backbone and train only the new head.
  Common recipe: head only first, then unfreeze (or just fine-tune everything gently).
- Usually the industry default for images: a pretrained ResNet / EfficientNet instead of
  designing blocks by hand; most useful when data is scarce and the domain is close to
  ImageNet (here the domain differs: handwritten characters, so gains are smaller).

## Is it the industry standard for a simple problem?

- A pretrained backbone is the standard **first baseline** for image tasks, even simple ones:
  it is cheap to try (a few lines, a few epochs) and often strong. It is not automatically the
  final choice. Decide on accuracy *and* parameter count, latency, memory and maintenance:
  for easy, MNIST-like data far from ImageNet, a small CNN can match it (session 2: 98.5-98.8%
  vs 99.1%, within noise, at 20x fewer parameters), so the small model may be the better
  deployment. Heavy tasks, scarce data, or photo-like domains are where pretraining pays most.
- Steps: (1) load the pretrained backbone; (2) replace the classification head; (3) adapt the
  input (channels, normalization, resolution); (4) train with a small `lr` (all layers, or
  head only first, then unfreeze); (5) compare against the simple baseline on the same split,
  keep the best checkpoint, evaluate the test set once; (6) pick by accuracy vs size/latency.

## Adapting a torchvision ResNet to your data

- Load: `models.resnet18(weights=models.ResNet18_Weights.DEFAULT)`; weights are downloaded once
  to `~/.cache/torch/hub/checkpoints/` (needs network the first time). `weights=None` gives the
  same architecture with random weights (use it to measure what pretraining buys).
- **Head**: the last layer `fc` has 1000 ImageNet classes; drop it (`children()[:-1]` gives
  `[B, 512, 1, 1]` after global average pooling) and add your own (`Flatten -> Linear(512, ...)
  -> ... -> Linear(.., n_classes)`). Only the new head starts random.
- **Why the new head's first `Linear` starts at 512**: its `in_features` must equal the number
  of features the backbone outputs, which is the channel count of the last stage after global
  average pooling collapses the spatial size (same rule as the session-2 CNN's
  `64 * 8 * 8`, but here the spatial part is 1x1). Not a free choice: 512 for ResNet-18/34,
  2048 for ResNet-50. Read it from the model (`resnet.fc.in_features`) instead of hardcoding.
  Only the head's *output* width (`hidden_size`) is free. Stage shapes for a 64x64 input:
  stem `[64,16,16]` -> layer1 `[64,16,16]` -> layer2 `[128,8,8]` -> layer3 `[256,4,4]` ->
  layer4 `[512,2,2]` -> avgpool `[512,1,1]` -> flatten `[512]`.
- **Channels**: ResNet expects 3 channels. For grayscale either repeat the channel
  (`x.expand(-1, 3, -1, -1)`, keeps all pretrained weights) or replace `conv1` with a 1-channel
  conv (summing its weights over the input channels keeps most of the pretrained signal).
- **Normalization**: the pretrained weights expect ImageNet statistics, mean
  `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`. Register them as buffers
  (`register_buffer`): saved in `state_dict`, moved by `.to(device)`, never trained.
- **Resolution**: ImageNet images are 224x224. The ResNet stem downsamples by 4 (stride-2 conv
  + max-pool), so a 64x64 input reaches the stages as 16x16 and ends at 2x2: it works, but
  upsampling (e.g. `F.interpolate` to 128) can help at a higher compute cost.
- Keep the same model contract as your other models (input `[B, 1, 64, 64]`, output
  `[B, 15]`) so `build_model("resnet", ...)` and the existing `train_model` work unchanged
  (see [dev-04-ml-project-structure](dev-04-ml-project-structure.md)).

## Measured on session 2 (ResNet-18, all layers trainable, Adam `lr=3e-4`, batch 64, same split)

| epoch | pretrained: val loss / acc | random init: val loss / acc |
|---|---|---|
| 1 | 0.082 / 0.975 | 3.036 / 0.419 |
| 2 | **0.038 / 0.991** | 0.984 / 0.705 |
| 3 | 0.052 / 0.987 | 0.628 / 0.843 |
| 4 | 0.163 / 0.959 | 0.501 / 0.839 |

- Pretraining is worth a lot for convergence: 97.5% after one epoch and 99.1% after two,
  against 84% after four epochs for the same architecture from random init (whose train
  accuracy was already 98.5%: a large train/val gap).
- Final accuracy is not clearly better than the small BatchNorm CNN (98.5-98.8%): 99.1% vs
  98.8% is within noise (standard error about 0.2-0.26 points on 2250 images), at about 20x
  the parameters (11.2M vs 0.55M) and about 10 s/epoch vs about 4 s on `mps`.
- The val curve is spiky (99.1% then 95.9% at epoch 4): keep the best checkpoint
  ([mlops-02-model-checkpointing](mlops-02-model-checkpointing.md)) and consider an LR
  scheduler. Single short runs: do not over-read small differences.

## Training settings

- Small `lr` (about 1e-4 to 1e-3 with Adam): large steps destroy the pretrained weights.
  Fewer epochs are needed (features already exist). Optional: **discriminative learning
  rates**, a smaller `lr` for the backbone than for the head, via optimizer parameter groups.
- **Discriminative learning rates** via optimizer parameter groups: the new head starts random
  and can take big steps, the pretrained backbone should move gently:
  `torch.optim.Adam([{"params": model.backbone.parameters(), "lr": 1e-4},
  {"params": model.head.parameters(), "lr": 1e-3}], weight_decay=1e-4)`. Each group can carry
  its own `lr` (and `weight_decay`); a top-level default applies to groups that omit it. It
  needs the model to expose the two parts as separate attributes (`backbone`, `head`). Because
  `main.train_model` builds one optimizer with a single `lr`, using groups means building the
  optimizer yourself (e.g. a `train_model` in `main_resnet.py` that reuses the epoch functions
  from `main.py`) instead of editing `main.py`.
  Measured (4 epochs, val acc per epoch): one lr 3e-4: 92.4/97.2/97.1/98.6; backbone 1e-4 +
  head 1e-3: 98.0/98.4/98.9/98.9; backbone 3e-5 + head 1e-3: 96.0/97.6/98.0/98.3. Groups
  converge faster (98% after epoch 1); too small a backbone lr (3e-5) underfits. Single run
  each, so differences under ~0.5 points are noise; the epoch-1 gap is the clear signal.
  Not "adaptive": the two lrs are fixed per parameter group for the whole run, chosen by
  hand. Adam's per-parameter adaptivity (scaling by gradient history) still applies on top
  of each group's base lr; changing lr over time is a separate tool, an lr scheduler
  (cosine decay, warmup), which combines with parameter groups.
- Gotcha with a frozen backbone: `model.train()` still puts the frozen BatchNorm layers in
  train mode, so they keep updating their running statistics. Keep the frozen part in
  `eval()` (override `train()`), otherwise "frozen" weights drift.
- Cost: ResNet-18 has about 11.2M parameters vs about 0.55M for the session-2 CNN; compare
  accuracy against size and time, not accuracy alone
  ([dl-07-cnn](dl-07-cnn.md), [mlops-01-hyperparameter-tuning](mlops-01-hyperparameter-tuning.md)).
