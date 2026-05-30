"""
Section 4.3 + 5 — Train and evaluate the multimodal fusion MLP.

Combines pre-computed CLIP image embeddings (already cached in
``models/campus_image_index/``) and freshly-computed DistilBERT-base text
embeddings into a single 1282-dim joint vector and trains a 3-layer MLP to
classify into the 20 KB locations.

The image-side labels are derived by mapping each image's category folder
to the *first* KB location with that category. This is a coarse mapping
(``student_service`` and ``faculty_office`` each have multiple matching
locations) — documented as a limitation in the report.

Outputs:
    models/fusion_mlp/fusion_mlp.pt
    models/fusion_mlp/config.json
    docs/figures/fusion_training_curves.png
    docs/figures/fusion_eval_metrics.txt
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.clip_retriever import FAISSIndex      # noqa: E402
from src.models.fusion import (                       # noqa: E402
    FusionCheckpoint, FusionMLP, IMAGE_DIM, TEXT_DIM, TextEmbedder,
    build_joint_input,
)

KB_PATH = ROOT / "data" / "knowledge_base.json"
TEXT_CORPUS = ROOT / "data" / "text" / "faq_corpus.json"
IMG_INDEX_DIR = ROOT / "models" / "campus_image_index"
MODEL_OUT = ROOT / "models" / "fusion_mlp"
FIGURES = ROOT / "docs" / "figures"

SEED = 42
EPOCHS = 30
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4


def load_kb() -> tuple[list[dict], dict[str, int]]:
    """Return (locations, location_id -> index)."""
    with KB_PATH.open(encoding="utf-8") as fh:
        locations = json.load(fh)["locations"]
    loc2idx = {loc["id"]: i for i, loc in enumerate(locations)}
    return locations, loc2idx


def category_to_canonical_location(
    locations: list[dict],
) -> dict[str, str]:
    """First KB location matching each category becomes the canonical label
    for any image in that category folder."""
    mapping: dict[str, str] = {}
    for loc in locations:
        mapping.setdefault(loc["category"], loc["id"])
    # Manual overrides for image categories that don't directly match any KB
    # category name. The image dataset uses "reception" as a folder name; in
    # the KB, the Main Reception Desk has category "student_service".
    overrides = {
        "reception": "reception",       # KB id is "reception"
    }
    mapping.update(overrides)
    return mapping


def build_training_samples(
    locations: list[dict],
    loc2idx: dict[str, int],
    text_embedder: TextEmbedder,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Returns (X [N, dim], y [N], modes [N])."""
    X: list[np.ndarray] = []
    y: list[int] = []
    modes: list[str] = []

    # --- Image-only samples -------------------------------------------------
    img_index = FAISSIndex.load(IMG_INDEX_DIR)
    cat2loc = category_to_canonical_location(locations)

    n_image = img_index.index.ntotal
    image_vectors = img_index.index.reconstruct_n(0, n_image)
    skipped_no_category = 0
    for vec, rec in zip(image_vectors, img_index.records):
        category = rec.extra.get("category")
        location_id = cat2loc.get(category)
        if location_id is None or location_id not in loc2idx:
            skipped_no_category += 1
            continue
        joint = build_joint_input(image_emb=vec, text_emb=None)
        X.append(joint)
        y.append(loc2idx[location_id])
        modes.append("image_only")

    # --- Text-only samples --------------------------------------------------
    with TEXT_CORPUS.open(encoding="utf-8") as fh:
        queries = json.load(fh)["queries"]

    print(f"Encoding {len(queries)} text queries with DistilBERT-base ...")
    BATCH = 32
    text_vectors = np.zeros((len(queries), TEXT_DIM), dtype="float32")
    for i in range(0, len(queries), BATCH):
        batch = [q["text"] for q in queries[i: i + BATCH]]
        text_vectors[i: i + len(batch)] = text_embedder.encode(batch)
        print(f"  batch {i // BATCH + 1}: encoded {len(batch)} queries")

    for q, vec in zip(queries, text_vectors):
        loc = q["target_location"]
        if loc not in loc2idx:
            continue
        joint = build_joint_input(image_emb=None, text_emb=vec)
        X.append(joint)
        y.append(loc2idx[loc])
        modes.append("text_only")

    print(f"\nSkipped {skipped_no_category} image(s) with no KB-category match.")
    return np.stack(X, axis=0), np.array(y, dtype=np.int64), modes


def stratified_split_indices(y: np.ndarray, val_ratio: float, seed: int):
    """Use sklearn — handles small classes better than torch.utils.random_split."""
    # Some classes only have 1 example (single image-only or text-only). The
    # stratifier needs at least 2. Drop locations that appear < 2 times from
    # the stratifier, place them in train.
    unique, counts = np.unique(y, return_counts=True)
    rare = {int(c) for c, n in zip(unique, counts) if n < 2}
    indices = np.arange(len(y))
    if rare:
        keep_mask = ~np.isin(y, list(rare))
        rare_idx = indices[~keep_mask]
        keep_idx = indices[keep_mask]
        tr, va = train_test_split(
            keep_idx, test_size=val_ratio,
            stratify=y[keep_mask], random_state=seed,
        )
        tr = np.concatenate([tr, rare_idx])
    else:
        tr, va = train_test_split(
            indices, test_size=val_ratio,
            stratify=y, random_state=seed,
        )
    return tr, va


def topk_accuracy(logits: torch.Tensor, labels: torch.Tensor, k: int) -> float:
    """Return top-k accuracy as a float."""
    _, topk = logits.topk(k, dim=-1)
    correct = (topk == labels.unsqueeze(1)).any(dim=1)
    return correct.float().mean().item()


def train(
    model: FusionMLP,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
) -> dict:
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=epochs,
    )
    loss_fn = torch.nn.CrossEntropyLoss()

    history = {
        "train_loss": [], "val_loss": [],
        "val_top1": [], "val_top3": [],
    }

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for X, y in train_loader:
            optimiser.zero_grad()
            logits = model(X)
            loss = loss_fn(logits, y)
            loss.backward()
            optimiser.step()
            epoch_loss += float(loss.item()) * X.size(0)
        epoch_loss /= len(train_loader.dataset)
        history["train_loss"].append(epoch_loss)

        model.eval()
        val_loss = 0.0
        all_logits, all_y = [], []
        with torch.inference_mode():
            for X, y in val_loader:
                logits = model(X)
                val_loss += float(loss_fn(logits, y).item()) * X.size(0)
                all_logits.append(logits)
                all_y.append(y)
        val_loss /= len(val_loader.dataset)
        logits = torch.cat(all_logits, dim=0)
        y_true = torch.cat(all_y, dim=0)
        top1 = topk_accuracy(logits, y_true, k=1)
        top3 = topk_accuracy(logits, y_true, k=3)
        history["val_loss"].append(val_loss)
        history["val_top1"].append(top1)
        history["val_top3"].append(top3)

        scheduler.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"  epoch {epoch:>3}: train_loss={epoch_loss:.4f}  "
                  f"val_loss={val_loss:.4f}  top1={top1:.3f}  top3={top3:.3f}")

    return history


def plot_curves(history: dict, out_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(epochs, history["train_loss"], label="train",
                 color="#2b6cb0", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="val",
                 color="#dd6b20", linewidth=2, linestyle="--")
    axes[0].set_title("Fusion MLP — loss per epoch",
                      fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].legend(loc="upper right", frameon=False)
    axes[0].spines[["top", "right"]].set_visible(False)

    axes[1].plot(epochs, history["val_top1"], label="top-1",
                 marker="o", color="#38a169")
    axes[1].plot(epochs, history["val_top3"], label="top-3",
                 marker="s", color="#805ad5")
    axes[1].set_title("End-to-end KB retrieval accuracy",
                      fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(loc="lower right", frameon=False)
    axes[1].spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_by_mode(
    model: FusionMLP,
    X: np.ndarray, y: np.ndarray, modes: list[str],
    val_idx: np.ndarray,
) -> dict:
    """Per-modality top-k accuracy on the held-out validation set."""
    model.eval()
    out: dict[str, dict] = {}
    val_modes = np.array(modes)[val_idx]
    for mode in sorted(set(val_modes)):
        mask = val_modes == mode
        if mask.sum() == 0:
            continue
        Xv = torch.from_numpy(X[val_idx][mask])
        yv = torch.from_numpy(y[val_idx][mask])
        with torch.inference_mode():
            logits = model(Xv)
        out[mode] = {
            "n":     int(mask.sum()),
            "top1":  topk_accuracy(logits, yv, k=1),
            "top3":  topk_accuracy(logits, yv, k=3),
        }
    return out


def main() -> int:
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    MODEL_OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    locations, loc2idx = load_kb()
    location_ids = [loc["id"] for loc in locations]
    print(f"Loaded {len(locations)} KB locations.\n")

    print("Loading DistilBERT-base for text embeddings ...")
    text_embedder = TextEmbedder()

    X, y, modes = build_training_samples(locations, loc2idx, text_embedder)
    print(f"\nTotal training samples : {len(X)}")
    print(f"  image-only           : {modes.count('image_only')}")
    print(f"  text-only            : {modes.count('text_only')}")

    train_idx, val_idx = stratified_split_indices(y, val_ratio=0.2, seed=SEED)
    print(f"\nTrain / val split: {len(train_idx)} / {len(val_idx)}")

    train_ds = TensorDataset(
        torch.from_numpy(X[train_idx]),
        torch.from_numpy(y[train_idx]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X[val_idx]),
        torch.from_numpy(y[val_idx]),
    )
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    model = FusionMLP(num_locations=len(locations))
    print(f"\nFusion MLP: {sum(p.numel() for p in model.parameters()):,} "
          f"parameters\n")

    history = train(model, train_loader, val_loader, epochs=EPOCHS)
    plot_curves(history, FIGURES / "fusion_training_curves.png")

    by_mode = evaluate_by_mode(model, X, y, modes, val_idx)

    final_top1 = history["val_top1"][-1]
    final_top3 = history["val_top3"][-1]

    metrics_lines = [
        "Section 4.3 + Section 5 — Fusion MLP evaluation",
        "=" * 60,
        "",
        f"Validation samples : {len(val_idx)}",
        f"Final top-1 acc    : {final_top1:.3f}",
        f"Final top-3 acc    : {final_top3:.3f}",
        "",
        "Per-modality validation accuracy:",
    ]
    for mode, m in by_mode.items():
        metrics_lines.append(
            f"  {mode:<14} n={m['n']:>3}  top1={m['top1']:.3f}  top3={m['top3']:.3f}"
        )
    (FIGURES / "fusion_eval_metrics.txt").write_text(
        "\n".join(metrics_lines), encoding="utf-8"
    )
    print("\n" + "\n".join(metrics_lines))

    # Persist checkpoint.
    ckpt = FusionCheckpoint(
        state_dict=model.state_dict(),
        num_locations=len(locations),
        location_ids=location_ids,
        image_dim=IMAGE_DIM,
        text_dim=TEXT_DIM,
        mask_dim=2,
    )
    ckpt.save(MODEL_OUT)
    print(f"\nSaved fusion model to {MODEL_OUT.relative_to(ROOT)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
