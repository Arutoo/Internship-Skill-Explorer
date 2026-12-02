"""Registry for skill extractors (lazy-imports torch / transformers)."""
from __future__ import annotations

from pathlib import Path

from .paths import MODELS
from .schema import Extractor

NEURAL_EXTRACTORS: tuple[str, ...] = ("bert", "jobbert")
ALL_EXTRACTORS: tuple[str, ...] = ("dictionary", *NEURAL_EXTRACTORS)


def _model_dir(name: str, models_dir: Path = MODELS) -> Path:
    return models_dir / name


def _is_model_ready(model_dir: Path) -> bool:
    return model_dir.is_dir() and (model_dir / "config.json").is_file()


def available_extractors(models_dir: Path = MODELS) -> list[str]:
    """Return extractor names ready to load.

    Always includes ``"dictionary"``. ``"bert"`` and ``"jobbert"`` are included
    only when their saved model directories exist.
    """
    names = ["dictionary"]
    for name in NEURAL_EXTRACTORS:
        if _is_model_ready(_model_dir(name, models_dir)):
            names.append(name)
    return names


def load_extractor(
    name: str,
    *,
    models_dir: Path = MODELS,
) -> Extractor:
    """Instantiate an extractor by name: ``dictionary``, ``bert``, or ``jobbert``."""
    if name == "dictionary":
        from .dictionary import DictionaryExtractor

        return DictionaryExtractor()

    if name in NEURAL_EXTRACTORS:
        model_dir = _model_dir(name, models_dir)
        if not _is_model_ready(model_dir):
            raise FileNotFoundError(
                f"Model directory for '{name}' not found or incomplete: {model_dir}"
            )
        from .ner import TransformerExtractor

        return TransformerExtractor(model_dir=model_dir, name=name)

    raise ValueError(f"Unknown extractor '{name}'. Expected one of {ALL_EXTRACTORS}.")
