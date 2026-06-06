"""Configuration loader using Hydra + OmegaConf."""

from pathlib import Path
from omegaconf import OmegaConf
from hydra import compose, initialize_config_dir

from config.schema import ExperimentConfig


def load_config(
    config_dir: str | Path = "../config",
    config_name: str = "default",
    overrides: list[str] | None = None,
) -> ExperimentConfig:
    """Load and validate experiment configuration.

    Args:
        config_dir: Path to config directory (relative to caller or absolute).
        config_name: YAML config name without extension.
        overrides: CLI-style overrides, e.g. ["model.hidden_dim=128"].

    Returns:
        Validated ExperimentConfig dataclass.
    """
    config_dir = str(Path(config_dir).resolve())

    with initialize_config_dir(config_dir=config_dir, version_base="1.3"):
        cfg = compose(config_name=config_name, overrides=overrides or [])

    # Validate via schema
    experiment_cfg = OmegaConf.to_object(cfg, ExperimentConfig)
    return experiment_cfg
