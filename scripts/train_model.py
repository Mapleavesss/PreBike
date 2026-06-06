#!/usr/bin/env python3
"""Standalone training script with proper train/val/test splits.

Loads pre-built graph splits from data/processed/graph_{train,val,test}.pt
(produced by run_pipeline.py) and trains with Lightning + EarlyStopping.

Usage:
    python scripts/train_model.py model.hidden_dim=128 model.max_epochs=200
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hydra
from omegaconf import DictConfig, OmegaConf
import torch
from torch.utils.data import DataLoader, TensorDataset
import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

from src.utils.logging import setup_logging
from src.utils.seed import set_seed, worker_init_fn
from src.models.stgnn.stgnn_model import STGNN

logger = setup_logging(__name__)


def load_splits(processed_dir: Path) -> dict[str, dict]:
    """Load train/val/test graph splits from disk.

    Returns:
        dict with 'train', 'val', 'test' graph dicts.
        Missing splits return empty dicts.
    """
    splits = {}
    for name in ["train", "val", "test"]:
        path = processed_dir / f"graph_{name}.pt"
        if path.exists():
            splits[name] = torch.load(path)
            n = len(splits[name].get("x", []))
            logger.info(f"Loaded {name} split: {n} samples from {path}")
        else:
            splits[name] = {}
            logger.warning(f"No pre-built {name} split at {path}")
    return splits


def make_loader(gd: dict, batch_size: int, shuffle: bool = False) -> DataLoader | None:
    """Build DataLoader from a graph dict."""
    if gd.get("x") is None or len(gd["x"]) == 0:
        return None
    edge_index = gd["edge_index"].unsqueeze(0).expand(len(gd["x"]), -1, -1)
    edge_weight = gd["edge_weight"].unsqueeze(0).expand(len(gd["x"]), -1)
    dataset = TensorDataset(gd["x"], edge_index, edge_weight, gd["y"])
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=0, worker_init_fn=worker_init_fn if shuffle else None,
    )


@hydra.main(config_path="../config", config_name="default", version_base="1.3")
def main(cfg: DictConfig):
    """Train ST-GNN with proper time-based train/val/test splits."""
    logger.info(f"Training: {cfg.experiment_name}")
    set_seed(cfg.seed)

    processed_dir = Path(cfg.data.processed_dir)
    splits = load_splits(processed_dir)

    train_gd = splits.get("train", {})
    val_gd = splits.get("val", {})
    test_gd = splits.get("test", {})

    if train_gd.get("x") is None or len(train_gd["x"]) == 0:
        raise FileNotFoundError(
            "No training split found. Run scripts/run_pipeline.py first to build graph splits."
        )

    train_loader = make_loader(train_gd, cfg.model.batch_size, shuffle=True)
    val_loader = make_loader(val_gd, cfg.model.batch_size, shuffle=False)

    n_train = len(train_loader.dataset)
    n_val = len(val_loader.dataset) if val_loader else 0
    logger.info(f"Train: {n_train} samples, Val: {n_val} samples")

    # Initialize model
    model = STGNN(
        node_feat_dim=train_gd["x"].shape[-1],
        hidden_dim=cfg.model.hidden_dim,
        num_layers=cfg.model.num_layers,
        T_in=cfg.model.T_in,
        T_out=cfg.model.T_out,
        kernel_size=cfg.model.kernel_size,
        dropout=cfg.model.dropout,
        lr=cfg.model.lr,
        weight_decay=cfg.model.weight_decay,
        adj_smoothness_lambda=cfg.model.adj_smoothness_lambda,
    )

    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        filename="stgnn-{epoch:03d}-{val_loss:.4f}",
    )
    early_stop_callback = EarlyStopping(
        monitor="val_loss",
        patience=cfg.model.patience,
        mode="min",
    )

    # Trainer
    trainer = L.Trainer(
        max_epochs=cfg.model.max_epochs,
        accelerator="auto",
        devices=1,
        log_every_n_steps=10,
        enable_progress_bar=True,
        callbacks=[checkpoint_callback, early_stop_callback],
    )

    # Train
    trainer.fit(model, train_loader, val_loader)

    # Save checkpoint
    output_dir = Path(cfg.data.output_dir) / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / f"{cfg.experiment_name}.ckpt"
    trainer.save_checkpoint(str(ckpt_path))
    logger.info(f"Model saved to {ckpt_path}")

    # Test evaluation
    if test_gd.get("x") is not None and len(test_gd["x"]) > 0:
        test_loader = make_loader(test_gd, cfg.model.batch_size, shuffle=False)
        test_results = trainer.test(model, test_loader)
        logger.info(f"Test results: {test_results}")

    logger.info("Training complete!")


if __name__ == "__main__":
    main()
