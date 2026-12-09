# PyTorch: the training loop

## The five steps per batch

```python
for x, y in dataloader:
    x, y = x.to(device), y.to(device)   # data and model must be on the same device
    optimizer.zero_grad()                # 1. clear old gradients
    y_ = model(x)                        # 2. forward pass
    loss = criterion(y_, y)              # 3. loss
    loss.backward()                      # 4. gradients (backprop)
    optimizer.step()                     # 5. update weights
```

- Gradients **accumulate** in `.grad` on every `backward()`. Without `zero_grad()` each
  step uses the sum of all previous gradients, so training diverges or behaves oddly.
- `optimizer = SGD(model.parameters(), lr=...)`: it must be given the parameters
  (`model.parameters()`), and it is created after the model is on its device.
- Epoch = one full pass over the dataset; step = one batch. Steps per epoch =
  `ceil(n_samples / batch_size)`.

## Structuring the epoch function

- A per-epoch function needs everything the loop uses, passed in as arguments:
  `train_single_epoch(model, loader, loss_fn, optimizer, device)`. Not just `lr`.
- Create the **optimizer and loss once** (in `train_model`), not inside the epoch function:
  re-creating the optimizer each epoch resets its state (momentum, Adam moments).
- Start with `model.train()`; return the epoch's mean loss (and accuracy) so the caller can
  log it. Weight by batch size: `total += loss.item() * x.size(0)`, then
  `/ len(loader.dataset)`.
- Mode switches: `model.train()` at the start of the train function and `model.eval()` at the
  start of the eval function (dropout / batch norm behave differently). No visible effect on
  a plain MLP, but omitting them is a latent bug. Eval also needs `torch.no_grad()` (or
  `@torch.no_grad()`): without it autograd builds a graph per batch (wasted memory/time).
- Return and log the per-epoch metrics from the caller (one line per epoch: train/val loss
  and accuracy); a run with no output cannot be judged. Train loss falling while val loss
  flattens or rises = overfitting.
- Adam is usually started at `lr=1e-3`; `0.01` works on small problems but is high.
- **Diagnosing "not learning":** if the loss sits at `ln(n_classes)` (2.708 for 15 classes)
  and the accuracy at chance (`1/n_classes`, 6.7%) and neither moves, the model has
  collapsed to a constant prediction. Most common cause: `lr` too high, which pushes many
  ReLU units to always output 0 ("dead ReLUs": zero output means zero gradient, so they never
  recover). Steps: lower `lr` by 10x, check on a tiny subset that the model can overfit it
  to ~0 loss, then look at initialisation/normalisation. The right `lr` depends on the
  architecture: session 2's MLP trained at 0.01, the same-optimizer CNN needed 1e-3.
- No need to return the model: `backward()` and `optimizer.step()` modify its parameters in
  place and the caller holds a reference to the same object (unlike `x = x.to(device)` for a
  tensor, which returns a new one).
- The epoch loss is for monitoring (is it going down, overfitting vs val, divergence, curves,
  reporting `val_loss` to Ray Tune); backprop only uses each batch's own `loss`. One batch's
  loss is noisy, the per-epoch average is the standard comparable number.
- Why `* x.size(0)` then `/ len(loader.dataset)`: `loss_fn` returns the batch **mean**;
  multiplying gives the batch sum; summing over batches and dividing by the number of
  **samples** gives the mean loss per sample. Dividing by `len(loader)` (batches) would be
  wrong. A plain mean of batch means over-weights a small last batch.
- For `CrossEntropyLoss` over `C` classes, an untrained model starts near `ln(C)` (about
  2.7 for 15 classes); use this as a sanity check on the first loss.
- A function body that is only comments is a `SyntaxError`; use `pass` or `...` as a
  placeholder.

## Hand-written loop vs training frameworks

- PyTorch has no built-in `fit()`; an explicit loop is standard (research, many production
  scripts). Reuse inside a project comes from a function that takes `model, loader, loss_fn,
  optimizer, device` as arguments, so it works for any model.
- Frameworks that own the loop: **PyTorch Lightning** (`training_step` +
  `configure_optimizers`, `Trainer.fit()` adds device placement, mixed precision,
  checkpointing, logging, multi-GPU), **Hugging Face `Trainer`** (mostly transformers),
  Ignite, fastai, Keras. **Accelerate** only abstracts device/distributed and keeps your loop.
- Hand loop: full control, easy to debug, no dependency; best for unusual training (GANs,
  RL, custom schedules); you add logging, checkpointing, early stopping yourself.
  Framework: less boilerplate, built-in extras, but you learn its callbacks and unusual
  training can fight it.
- Learn the manual loop first: every framework runs these same five steps inside.
- Where Lightning would enter a project like session 2 (what each hand-written piece becomes):
  `Dataset` / `get_dataloaders` and the `nn.Module` architectures stay unchanged (the module is
  wrapped in a `LightningModule`); `train_single_epoch` / `eval_single_epoch` become
  `training_step` / `validation_step` (one batch, no loop, no `.to(device)`, no
  `zero_grad` / `backward`); the optimizer (and LR scheduler) go in `configure_optimizers`;
  the epoch loop becomes `Trainer(max_epochs=...).fit(module, train_loader, val_loader)`;
  device handling is automatic; best-checkpoint saving is the `ModelCheckpoint(monitor=
  "val_loss", mode="min")` callback, early stopping is `EarlyStopping(monitor="val_loss",
  patience=N)`, the final test is `trainer.test(..., ckpt_path="best",
  dataloaders=test_loader)`. Ray Tune has a Lightning callback to report `val_loss`. Checkpointing,
  early stopping and schedulers are where a framework saves the most code.
## Logging the loss

- `loss` is a tensor attached to the graph; use `loss.item()` to get a Python float.
  Appending `loss` itself keeps the whole graph alive (memory leak).
- Keep two things: a per-step list (for a curve) and a per-epoch average
  (`epoch_loss / n_batches`) for printing. A noisy per-step curve is normal with
  small batches.
- With a smaller last batch, a plain mean of batch losses is slightly biased; weight by
  batch size if it matters (see [dl-05-train-eval-split.md](dl-05-train-eval-split.md)).
- `matplotlib`: `plt.plot(history)`, then `plt.show()`. Headless runs (no display):
  `MPLBACKEND=Agg python script.py` (it only warns that `show()` does nothing).

## Choosing the device

```python
if torch.cuda.is_available():            device = torch.device("cuda")
elif torch.backends.mps.is_available():  device = torch.device("mps")   # Apple Silicon
else:                                    device = torch.device("cpu")
```

- On a Mac the GPU backend is `mps`, not `cuda`. A plain `cuda`-or-`cpu` check silently
  leaves the Mac GPU unused. Macs have no CUDA (NVIDIA only).
- MPS = Metal Performance Shaders, Apple's GPU framework; PyTorch uses it to run tensors on
  the GPU of Apple Silicon (M1 and later). CPU and GPU share the same (unified) memory.
- Gotchas: no `float64` on MPS (use `float32`); a few ops are not implemented and raise an
  error, `PYTORCH_ENABLE_MPS_FALLBACK=1` runs those on the CPU; tiny models may not be
  faster than CPU because of the transfer overhead; results can differ slightly in the
  last decimals between `mps` and `cpu`.
- `model.to(device)` moves the parameters in place; tensors need `x = x.to(device)`
  (it returns a new tensor).
- Mental model: a tensor lives in CPU or GPU memory, and an operation needs all inputs on
  the same device. `device` is just a label. The `DataLoader` builds batches on the **CPU**
  (JPG decoding and pandas run there), the model's weights are on the GPU, so each batch must
  be moved before the forward pass: `x, y = x.to(device), y.to(device)` (`y` too, because the
  loss compares logits and labels). Error if not: `Expected all tensors to be on the same
  device`.
- Creating directly on the device is possible: `torch.zeros(3, device=device)`,
  `nn.Linear(..., device=device)`, `with torch.device(device): model = MyModel()`, or the
  global `torch.set_default_device(device)` (hides where data lives, less used in project
  code). `MyModel(...).to(device)` stays the usual line: simple, model-agnostic, cheap for
  small models. Huge models are built on the device or on `meta` (no memory) to avoid
  building on the CPU first and copying.
- Data batches cannot be created on the GPU: they come from disk (JPG decode, pandas,
  `DataLoader` workers are CPU). GPU decoding (`torchvision.io.decode_jpeg(device="cuda")`)
  is CUDA-only. For speed on CUDA: `DataLoader(pin_memory=True)` +
  `x.to(device, non_blocking=True)`; little gain on `mps`.
- Move per batch, not the whole dataset: a big dataset will not fit in GPU memory.
- Loss function and optimizer need no `.to()`: the loss runs where its inputs are, the
  optimizer follows the parameters (create it after `model.to(device)`). Timing: model once
  before training, data every batch, nothing else.
- Exception: a loss that stores tensors, e.g. `CrossEntropyLoss(weight=class_weights)` for
  class imbalance, needs `loss_fn.to(device)` (or the weights built on the device). The
  optimizer cannot be moved; its state (momentum, Adam moments) is created lazily on the
  parameters' device at the first `step()`.
- Debug: print `x.device` and `next(model.parameters()).device`. To log a GPU tensor use
  `.item()` (Python number); `.numpy()` needs `.cpu()` first.

## Learning rate and convergence

- `lr` is the most sensitive hyperparameter. Too high: loss oscillates or becomes `nan`;
  too low: the loss moves very slowly.
- Quick experiment (session 1, regression to 0): `lr=0.1, 5 epochs` went from loss
  0.029 to 0.010; `lr=0.01` with 100k samples (1000 steps per epoch) reached 0.0007 in
  3 epochs, because more steps also means more progress. Both `lr` and the number of
  steps matter.
- This kind of comparison is exactly what hyperparameter tuning automates.
