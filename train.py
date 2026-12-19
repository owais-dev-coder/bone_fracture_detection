"""Train and evaluate the fracture classifier.

    python train.py --data path/to/dataset

Accepted dataset layouts (folder names are matched loosely, e.g. "not fractured",
"Non_fractured" and "normal" all mean the Normal class):

    dataset/train/{fractured,normal}/   dataset/{fractured,normal}/
    dataset/val/{fractured,normal}/     (split 70/15/15 automatically)
    dataset/test/{fractured,normal}/

Writes saved_model/fracture_model.keras, training_history.json and evaluation.json.
Every number in those files comes from this run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from preprocessing import InvalidImageError, letterbox, load_xray

ROOT = Path(__file__).resolve().parent
EXTENSIONS = {".jpg", ".jpeg", ".png"}
FRACTURE_NAMES = {"fractured", "fracture"}
NORMAL_NAMES = {"normal", "notfractured", "nonfractured", "nofracture", "unfractured"}
THRESHOLD = 0.5


def class_of(folder: Path) -> int | None:
    key = re.sub(r"[^a-z]", "", folder.name.lower())
    if key in FRACTURE_NAMES:
        return 1
    if key in NORMAL_NAMES:
        return 0
    return None


def find_split(data: Path, *names: str) -> Path | None:
    for child in sorted(data.iterdir()):
        if child.is_dir() and child.name.lower() in names:
            return child
    return None


def list_files(folder: Path) -> list[tuple[Path, int]]:
    items: list[tuple[Path, int]] = []
    found: set[int] = set()
    for child in sorted(folder.iterdir()):
        label = class_of(child) if child.is_dir() else None
        if label is None:
            continue
        found.add(label)
        items += [(p, label) for p in sorted(child.rglob("*"))
                  if p.suffix.lower() in EXTENSIONS]
    if found != {0, 1}:
        sys.exit(f"'{folder}' needs a fractured folder and a normal folder.")
    return items


def stratified_split(items, fraction: float, seed: int):
    """Split into (rest, held_out), keeping the class balance in both."""
    rng = np.random.default_rng(seed)
    rest, held = [], []
    for label in (0, 1):
        group = [item for item in items if item[1] == label]
        order = rng.permutation(len(group))
        cut = max(1, round(len(group) * fraction))
        held += [group[i] for i in order[:cut]]
        rest += [group[i] for i in order[cut:]]
    return rest, held


def collect_splits(data: Path, seed: int):
    train_dir = find_split(data, "train", "training")
    if train_dir is None:
        items = list_files(data)
        rest, test = stratified_split(items, 0.15, seed)
        train, val = stratified_split(rest, 0.15 / 0.85, seed)
        return train, val, test

    test_dir = find_split(data, "test", "testing")
    if test_dir is None:
        sys.exit("Found a train folder but no test folder. A separate test set is required.")
    train, test = list_files(train_dir), list_files(test_dir)
    val_dir = find_split(data, "val", "valid", "validation")
    if val_dir:
        val = list_files(val_dir)
    else:
        train, val = stratified_split(train, 0.15, seed)
    return train, val, test


def _read(item):
    path, label = item
    try:
        pixels = letterbox(load_xray(path, reject_colour=False))
    except InvalidImageError:
        return None
    return pixels, label, hashlib.md5(pixels.tobytes()).hexdigest()


def load_split(name: str, items, exclude: set[str]):
    """Load images, skipping unreadable files and copies of images in `exclude`."""
    with ThreadPoolExecutor() as pool:
        results = list(pool.map(_read, items))
    readable = [r for r in results if r is not None]
    kept = [r for r in readable if r[2] not in exclude]
    unreadable, leaked = len(results) - len(readable), len(readable) - len(kept)
    labels = np.array([r[1] for r in kept], dtype=np.int64)
    print(f"{name:>5}: {len(kept)} images ({int(labels.sum())} fractured, "
          f"{int((labels == 0).sum())} normal); skipped {unreadable} unreadable, "
          f"{leaked} duplicated in another split")
    if len(set(labels.tolist())) < 2:
        sys.exit(f"The {name} split needs readable images from both classes.")
    return np.stack([r[0] for r in kept]), labels, {r[2] for r in kept}


def make_dataset(images, labels, batch_size: int, augmentation=None, seed: int = 42):
    import tensorflow as tf

    x = tf.constant(images)
    y = tf.constant(labels.astype("float32")[:, None])
    ds = tf.data.Dataset.range(len(labels))
    if augmentation is not None:
        ds = ds.shuffle(len(labels), seed=seed, reshuffle_each_iteration=True)

    def prepare(index):
        batch = tf.cast(tf.gather(x, index), tf.float32) / 255.0  # same as normalize()
        batch = tf.image.grayscale_to_rgb(batch[..., None])
        if augmentation is not None:
            batch = augmentation(batch, training=True)
        return batch, tf.gather(y, index)

    return ds.batch(batch_size).map(prepare).prefetch(tf.data.AUTOTUNE)


def write_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2))
    temp.replace(path)


def parse_args():
    parser = argparse.ArgumentParser(description="Train the fracture classifier.")
    parser.add_argument("--data", required=True, type=Path, help="dataset folder")
    parser.add_argument("--arch", default="mobilenetv2",
                        choices=("mobilenetv2", "densenet121", "cnn"))
    parser.add_argument("--epochs", type=int, default=None,
                        help="first-phase epochs (default: 12, or 40 from scratch)")
    parser.add_argument("--fine-tune-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-pretrained", action="store_true",
                        help="do not download ImageNet weights")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.data.is_dir():
        sys.exit(f"Dataset folder not found: {args.data}")

    train_items, val_items, test_items = collect_splits(args.data, args.seed)

    # Test is loaded first so any copy of a test image is removed from train/val.
    x_test, y_test, test_hashes = load_split("test", test_items, set())
    x_val, y_val, val_hashes = load_split("val", val_items, test_hashes)
    x_train, y_train, _ = load_split("train", train_items, test_hashes | val_hashes)

    import keras
    from sklearn.metrics import (accuracy_score, confusion_matrix,
                                 precision_recall_fscore_support, roc_auc_score)

    from model import build_augmentation, build_model, compile_model, unfreeze_top

    keras.utils.set_random_seed(args.seed)
    pretrained = args.arch != "cnn" and not args.no_pretrained
    model, backbone = build_model(args.arch, pretrained=pretrained)
    compile_model(model, 1e-3)

    train_ds = make_dataset(x_train, y_train, args.batch_size,
                            build_augmentation(args.seed), args.seed)
    val_ds = make_dataset(x_val, y_val, args.batch_size)

    counts = np.bincount(y_train, minlength=2)
    class_weight = {i: float(len(y_train) / (2 * counts[i])) for i in (0, 1)}

    model_dir = ROOT / "saved_model"
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / "fracture_model.keras"
    # Remove results of earlier runs so they can never be shown for this model.
    for stale in (ROOT / "evaluation.json", ROOT / "training_history.json"):
        stale.unlink(missing_ok=True)

    def callbacks(best_so_far=None):
        return [
            keras.callbacks.ModelCheckpoint(
                str(model_path), monitor="val_loss", save_best_only=True,
                initial_value_threshold=best_so_far),
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5 if pretrained else 8,
                restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.3, patience=2 if pretrained else 4,
                min_lr=1e-7),
        ]

    epochs = args.epochs or (12 if pretrained else 40)
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                        class_weight=class_weight, callbacks=callbacks(), verbose=2).history
    fine_tune_start = None

    if pretrained and args.fine_tune_epochs > 0:
        print("\nFine-tuning the top layers")
        best_val_loss = min(history["val_loss"])
        unfreeze_top(backbone, 30 if args.arch == "mobilenetv2" else 60)
        compile_model(model, 1e-5)
        fine = model.fit(train_ds, validation_data=val_ds, epochs=args.fine_tune_epochs,
                         class_weight=class_weight,
                         callbacks=callbacks(best_val_loss), verbose=2).history
        fine_tune_start = len(history["loss"]) + 1
        for key in history:
            history[key] = history[key] + fine.get(key, [])

    if not model_path.exists():
        sys.exit("Training produced no usable model (validation loss was never finite).")

    best = keras.models.load_model(model_path, compile=False)
    test_ds = make_dataset(x_test, y_test, args.batch_size)
    probabilities = best.predict(test_ds, verbose=0).ravel()
    predicted = (probabilities >= THRESHOLD).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predicted, average="binary", zero_division=0)
    matrix = confusion_matrix(y_test, predicted, labels=[0, 1])
    tn, fp = int(matrix[0, 0]), int(matrix[0, 1])

    write_json(ROOT / "training_history.json", {
        **{k: [float(v) for v in history[k]]
           for k in ("accuracy", "val_accuracy", "loss", "val_loss")},
        "fine_tune_start": fine_tune_start,
    })
    evaluation = {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "specificity": tn / max(tn + fp, 1),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": matrix.tolist(),
        "threshold": THRESHOLD,
        "test_samples": int(len(y_test)),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_json(ROOT / "evaluation.json", evaluation)

    print("\nTest results")
    for key in ("accuracy", "precision", "recall", "f1_score", "specificity", "roc_auc"):
        print(f"  {key:<12} {evaluation[key]:.4f}")
    print(f"  confusion    [[TN, FP], [FN, TP]] = {evaluation['confusion_matrix']}")
    print(f"\nModel saved to {model_path}. Start the app with: streamlit run app.py")


if __name__ == "__main__":
    main()
