"""Invariantes reutilizáveis para diagnósticos do STConvS2S."""

from __future__ import annotations

import numpy as np


def require_target_alignment(
    saved_target: np.ndarray,
    cases: np.ndarray,
    anchors: np.ndarray,
    horizons: np.ndarray,
) -> None:
    expected = np.stack(
        [np.stack([cases[int(anchor) + int(h)] for h in horizons]) for anchor in anchors]
    )
    if saved_target.shape != expected.shape or not np.array_equal(saved_target, expected):
        raise AssertionError("Alvos desalinhados do contrato anchor + horizon")


def require_anchor_dates(
    saved_dates: np.ndarray, dates: np.ndarray, anchors: np.ndarray
) -> None:
    expected = dates[anchors].astype("datetime64[D]").astype(str)
    if not np.array_equal(saved_dates.astype(str), expected):
        raise AssertionError("Datas das âncoras desalinhadas")


def require_observation_mask(mask: np.ndarray, expected_cells: int) -> None:
    if mask.dtype != np.bool_:
        raise AssertionError("Máscara CNES deve ser booleana")
    if int(mask.sum()) != int(expected_cells):
        raise AssertionError(
            f"Número de células CNES divergente: {mask.sum()} != {expected_cells}"
        )


def require_train_only_pos_weight_scope(config: dict) -> None:
    if config.get("pos_weight_scope") != "train-anchors":
        raise AssertionError("pos_weight não está restrito às âncoras de treino")


def require_finite_nonexplosive(
    prediction: np.ndarray,
    rate: np.ndarray,
    maximum_training_target: float,
    explosion_factor: float = 100.0,
) -> None:
    if not np.isfinite(prediction).all() or not np.isfinite(rate).all():
        raise AssertionError("Previsão ou taxa não finita")
    limit = float(maximum_training_target) * float(explosion_factor)
    if float(np.max(prediction)) > limit or float(np.max(rate)) > limit:
        raise AssertionError(
            f"Saída explosiva: limite={limit}, pred={np.max(prediction)}, rate={np.max(rate)}"
        )

