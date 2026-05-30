"""
Section 4.2 — Fine-tune DistilBERT for campus-intent classification.

Trains ``distilbert-base-uncased`` for 6-way intent classification on the
160 / 40 stratified split of ``data/text/faq_corpus.json``. Per the brief:

    "Track and visualise training metrics (loss curves, accuracy per epoch)
     using HuggingFace Trainer's built-in logging or matplotlib."

We use HF Trainer for training and then write our own metric plots since
Trainer's TensorBoard output isn't part of the report's required artefacts.

Outputs:
    models/intent_classifier/        — fine-tuned model + tokenizer
    docs/figures/intent_training_curves.png
    docs/figures/intent_confusion_matrix.png
    docs/figures/intent_eval_metrics.txt
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.intent_classifier import (   # noqa: E402
    BASE_MODEL, ID2LABEL, INTENTS, LABEL2ID, build_dataset,
)
from src.preprocessing.text import load_corpus, stratified_split   # noqa: E402

CORPUS_PATH = ROOT / "data" / "text" / "faq_corpus.json"
MODEL_DIR = ROOT / "models" / "intent_classifier"
FIGURES = ROOT / "docs" / "figures"
LOGS_DIR = ROOT / "logs" / "intent_classifier"

SEED = 42
EPOCHS = 5
BATCH_SIZE = 16
LR = 5e-5
WEIGHT_DECAY = 0.01


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy":  accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, average="macro", zero_division=0),
        "recall":    recall_score(labels, preds, average="macro", zero_division=0),
        "f1":        f1_score(labels, preds, average="macro", zero_division=0),
    }


def plot_training_curves(history: list[dict], out_path: Path) -> None:
    # Trainer's log history mixes train- and eval-step entries.
    train_loss_steps, train_losses = [], []
    eval_loss_steps, eval_losses, eval_acc, eval_f1 = [], [], [], []
    for entry in history:
        if "loss" in entry and "eval_loss" not in entry:
            train_loss_steps.append(entry["epoch"])
            train_losses.append(entry["loss"])
        if "eval_loss" in entry:
            eval_loss_steps.append(entry["epoch"])
            eval_losses.append(entry["eval_loss"])
            eval_acc.append(entry.get("eval_accuracy", np.nan))
            eval_f1.append(entry.get("eval_f1", np.nan))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(train_loss_steps, train_losses,
                 label="train loss", color="#2b6cb0")
    axes[0].plot(eval_loss_steps, eval_losses, "--",
                 label="val loss", color="#dd6b20", marker="o")
    axes[0].set_title("Loss per epoch", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].legend(loc="upper right", frameon=False)
    axes[0].spines[["top", "right"]].set_visible(False)

    axes[1].plot(eval_loss_steps, eval_acc, label="accuracy",
                 marker="o", color="#38a169")
    axes[1].plot(eval_loss_steps, eval_f1, label="macro F1",
                 marker="s", color="#805ad5")
    axes[1].set_title("Validation accuracy & F1 per epoch",
                      fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(loc="lower right", frameon=False)
    axes[1].spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(INTENTS))))

    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(cm, cmap="Blues", aspect="equal")
    ax.set_xticks(range(len(INTENTS)))
    ax.set_yticks(range(len(INTENTS)))
    ax.set_xticklabels(INTENTS, rotation=30, ha="right")
    ax.set_yticklabels(INTENTS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Validation-set confusion matrix",
                 fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax, label="count")

    for i in range(len(INTENTS)):
        for j in range(len(INTENTS)):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    queries = load_corpus(CORPUS_PATH)
    train_q, val_q = stratified_split(queries, val_ratio=0.2, seed=SEED)
    print(f"Train queries : {len(train_q)}")
    print(f"Val queries   : {len(val_q)}\n")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(INTENTS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    train_ds = build_dataset(train_q, tokenizer)
    val_ds = build_dataset(val_q, tokenizer)
    keep_cols = ["input_ids", "attention_mask", "label"]
    train_ds = train_ds.remove_columns(
        [c for c in train_ds.column_names if c not in keep_cols]
    )
    val_ds = val_ds.remove_columns(
        [c for c in val_ds.column_names if c not in keep_cols]
    )

    args = TrainingArguments(
        output_dir=str(LOGS_DIR),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LR,
        weight_decay=WEIGHT_DECAY,
        eval_strategy="epoch",
        save_strategy="no",
        logging_strategy="epoch",
        report_to="none",
        seed=SEED,
        disable_tqdm=False,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    print(f"Training {EPOCHS} epochs on CPU...")
    trainer.train()

    # Save final model.
    trainer.save_model(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))
    print(f"\nModel saved to {MODEL_DIR.relative_to(ROOT)}\n")

    # Final validation predictions (for confusion matrix + classification report).
    predictions = trainer.predict(val_ds)
    y_true = predictions.label_ids
    y_pred = np.argmax(predictions.predictions, axis=-1)

    report = classification_report(
        y_true, y_pred,
        target_names=INTENTS, digits=3, zero_division=0,
    )

    plot_training_curves(
        trainer.state.log_history,
        FIGURES / "intent_training_curves.png",
    )
    plot_confusion_matrix(
        y_true, y_pred, FIGURES / "intent_confusion_matrix.png"
    )

    metrics_txt = FIGURES / "intent_eval_metrics.txt"
    overall = {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall":    recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1":        f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    lines = [
        "Section 4.2 — DistilBERT intent classifier — final validation metrics",
        "=" * 72,
        f"  accuracy  : {overall['accuracy']:.3f}",
        f"  precision : {overall['precision']:.3f}  (macro)",
        f"  recall    : {overall['recall']:.3f}  (macro)",
        f"  f1        : {overall['f1']:.3f}  (macro)",
        "",
        "Per-class report:",
        report,
    ]
    metrics_txt.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    print(f"\nWrote: {FIGURES.relative_to(ROOT) / 'intent_training_curves.png'}")
    print(f"Wrote: {FIGURES.relative_to(ROOT) / 'intent_confusion_matrix.png'}")
    print(f"Wrote: {metrics_txt.relative_to(ROOT)}")

    # Persist the raw log-history JSON for later inspection.
    with (LOGS_DIR / "log_history.json").open("w", encoding="utf-8") as fh:
        json.dump(trainer.state.log_history, fh, indent=2)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
