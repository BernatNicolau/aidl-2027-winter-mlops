def accuracy(logits, true_labels):
    """Fraction of correct predictions in a batch. Argument order: (logits, labels)."""
    # logits are the raw model outputs `[B, n_classes]`; no softmax is needed because the
    # largest score is also the largest probability.
    preds = logits.argmax(-1)  # predicted class per sample, `[B]`
    # `view_as` makes the labels the same shape as `preds`; `.cpu().numpy()` moves the
    # result off the GPU, so this returns a numpy float and needs no `.item()`.
    acc = (preds == true_labels.view_as(preds)).float().detach().cpu().numpy().mean()
    return acc
