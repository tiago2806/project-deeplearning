import os

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
from tensorflow.keras import callbacks


def encode_labels(frame, class_to_index):
    encoded = frame["description"].map(class_to_index)

    if encoded.isna().any():
        raise ValueError("Unknown labels found in the dataset.")

    return encoded.to_numpy(dtype=np.int32)


FOCUS_METRIC = "macro_f1"


class MacroF1(callbacks.Callback):
    """Computes validation macro-F1 at the end of each epoch."""
    def __init__(self, ds, y_true, name="val_macro_f1"):
        super().__init__()
        self.ds, self.y_true, self.name = ds, y_true, name

    def on_epoch_end(self, epoch, logs=None):
        y_pred = self.model.predict(self.ds, verbose=0).argmax(axis=1)
        logs[self.name] = f1_score(self.y_true, y_pred, average="macro")


def plot_history(history, title="Model", focus_metric=FOCUS_METRIC):
    """Left: focus metric (best val epoch marked). Right: loss."""
    h = history.history
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    panels = [
        (focus_metric, focus_metric.replace("_", " ").title(), max),
        ("loss", "Loss", min),
    ]

    for ax, (metric, label, best_fn) in zip(axes, panels):
        val = h[f"val_{metric}"]
        best = best_fn(range(len(val)), key=val.__getitem__)

        if metric in h:                      # macro_f1 has no train curve
            ax.plot(h[metric], label="train")
        ax.plot(val, label="validation")
        ax.axvline(best, color="gray", linestyle="--", alpha=0.6)
        ax.set_title(f"{title} - {label} (best val: {val[best]:.3f} @ epoch {best + 1})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.legend()

    plt.tight_layout()
    plt.show()


def evaluate_model(model, ds, y_true):
    """Return accuracy and macro-F1 for a dataset, plus the predictions."""
    y_pred = model.predict(ds).argmax(axis=1)
    return {
        "accuracy": (y_pred == y_true).mean(),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
    }, y_pred