#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate a trained STConvS2S E1 checkpoint on val/test.

Outputs:
  - metrics_<split>.json
  - metrics_<split>.csv
  - predictions_<split>.npz

The prediction archive stores both continuous counts and final integer counts:
  pred_counts     (N, 28, 11, 21)
  pred_rounded    (N, 28, 11, 21)
  target          (N, 28, 11, 21)
  anchor_dates    (N,)
  horizons        (28,)
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "arboseer" / "src"
sys.path.insert(0, str(SRC_ROOT))

from data.rj_dengue_clean_dataset import RJDengueCleanDataset  # noqa: E402
from data.spatiotemporal_tensor_dataset import SpatiotemporalTensorDataset  # noqa: E402
from data.causal_epidemiological_dataset import CausalEpidemiologicalTensorDataset  # noqa: E402
import train_stconv_s2s_e1 as trainer  # noqa: E402
from models.stconv_s2s import (  # noqa: E402
    STConvS2SGrid,
    STConvS2SOfficialRGrid,
    STConvS2SOfficialRHurdleGrid,
    STConvS2SOfficialRNegativeBinomialGrid,
    STConvS2SUpstreamRGrid,
    STConvS2SUpstreamRHurdleGrid,
    count_parameters,
)
from train_stconv_s2s_e1 import (  # noqa: E402
    assert_prediction_shape,
    compute_loss,
    compute_auto_pos_weight,
    finalize_metric_pair,
    make_active_mask,
    make_observation_mask,
    metric_accumulator,
    pred_to_counts,
    to_model_tensors,
    update_metric_pair,
)

LOG = logging.getLogger("eval_stconv_s2s_e1")


def setup_logging(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(outdir / "eval.log", encoding="utf-8"),
        ],
    )


def build_model(config: dict) -> torch.nn.Module:
    model_name = config.get("model", "official-r")
    grid_h = int(config.get("grid_h", 11))
    grid_w = int(config.get("grid_w", 21))
    in_channels = int(config.get("in_channels", 45))
    t_in = int(config.get("input_steps", 28))
    t_out = int(config.get("output_steps", 28))
    if model_name == "minimal":
        return STConvS2SGrid(
            in_channels=in_channels,
            hidden_channels=int(config.get("hidden_channels", 16)),
            out_channels=1,
            t_in=t_in,
            t_out=t_out,
            temporal_layers=int(config.get("temporal_layers", 2)),
            spatial_layers=int(config.get("spatial_layers", 2)),
            dropout=float(config.get("dropout", 0.1)),
        )
    if model_name == "official-r":
        return STConvS2SOfficialRGrid(
            in_channels=in_channels,
            hidden_channels=int(config.get("hidden_channels", 16)),
            out_channels=1,
            t_in=t_in,
            t_out=t_out,
            num_layers=int(config.get("temporal_layers", 2)),
            kernel_size=3,
            dropout=float(config.get("dropout", 0.1)),
            height=grid_h,
            width=grid_w,
            norm_type=str(config.get("norm_type", "batch")),
            norm_groups=int(config.get("norm_groups", 0)) or None,
            output_link=str(config.get("output_link", "identity")),
        )
    if model_name == "official-r-hurdle":
        return STConvS2SOfficialRHurdleGrid(
            in_channels=in_channels,
            hidden_channels=int(config.get("hidden_channels", 16)),
            t_in=t_in,
            t_out=t_out,
            num_layers=int(config.get("temporal_layers", 2)),
            kernel_size=3,
            dropout=float(config.get("dropout", 0.1)),
            height=grid_h,
            width=grid_w,
            norm_type=str(config.get("norm_type", "batch")),
            norm_groups=int(config.get("norm_groups", 0)) or None,
            direct_history_channel=(int(config.get("direct_history_channel", -1)) if int(config.get("direct_history_channel", -1)) >= 0 else None),
            direct_history_mean=float(config.get("direct_history_mean", 0.0)),
            direct_history_std=float(config.get("direct_history_std", 1.0)),
        )
    if model_name == "official-r-negbin":
        return STConvS2SOfficialRNegativeBinomialGrid(
            in_channels=in_channels, hidden_channels=int(config.get("hidden_channels", 16)),
            t_in=t_in, t_out=t_out, num_layers=int(config.get("temporal_layers", 2)),
            kernel_size=3, dropout=float(config.get("dropout", 0.1)),
            height=grid_h, width=grid_w, norm_type=str(config.get("norm_type", "batch")),
            norm_groups=int(config.get("norm_groups", 0)) or None,
        )
    if model_name == "upstream-r":
        return STConvS2SUpstreamRGrid(
            in_channels=in_channels,
            hidden_channels=int(config.get("hidden_channels", 16)),
            out_channels=1,
            t_in=t_in,
            t_out=t_out,
            num_layers=int(config.get("temporal_layers", 2)),
            kernel_size=3,
            dropout=float(config.get("dropout", 0.1)),
            device=str(config.get("device", "cpu")),
            height=grid_h,
            width=grid_w,
        )
    if model_name == "upstream-r-hurdle":
        return STConvS2SUpstreamRHurdleGrid(
            in_channels=in_channels,
            hidden_channels=int(config.get("hidden_channels", 16)),
            t_in=t_in,
            t_out=t_out,
            num_layers=int(config.get("temporal_layers", 2)),
            kernel_size=3,
            dropout=float(config.get("dropout", 0.1)),
            device=str(config.get("device", "cpu")),
            height=grid_h,
            width=grid_w,
        )
    raise ValueError(f"Modelo desconhecido no checkpoint: {model_name}")


def write_metrics(metrics: dict[str, float], outdir: Path, split: str) -> None:
    with open(outdir / f"metrics_{split}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(outdir / f"metrics_{split}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(metrics))
        writer.writeheader()
        writer.writerow(metrics)


def average_precision_binary(labels: np.ndarray, scores: np.ndarray) -> float:
    """Average precision (area under the precision-recall step curve)."""
    labels = np.asarray(labels, dtype=bool).reshape(-1)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    positives = int(labels.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    ranked = labels[order]
    cumulative_tp = np.cumsum(ranked)
    precision = cumulative_tp / np.arange(1, len(ranked) + 1)
    return float(precision[ranked].sum() / positives)


@torch.no_grad()
def evaluate_checkpoint(args: argparse.Namespace) -> dict[str, float]:
    checkpoint_path = Path(args.checkpoint).resolve()
    checkpoint = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
    config = checkpoint.get("config", {})
    loss_name = args.loss or config.get("loss", "mse_log1p")
    trainer.EXPECTED_T_IN = int(config.get("input_steps", 28))
    trainer.EXPECTED_T_OUT = int(config.get("output_steps", 28))
    trainer.EXPECTED_CHANNELS = int(config.get("in_channels", 45))
    canonical_horizons = (
        list(range(1, trainer.EXPECTED_T_OUT + 1))
        if trainer.EXPECTED_T_OUT <= 4
        else [1, 7, 14, 21, 28]
    )
    trainer.EVAL_HORIZONS = [
        h for h in canonical_horizons if h <= trainer.EXPECTED_T_OUT
    ]
    if trainer.EXPECTED_T_OUT not in trainer.EVAL_HORIZONS:
        trainer.EVAL_HORIZONS.append(trainer.EXPECTED_T_OUT)

    outdir = Path(args.output_dir) if args.output_dir else checkpoint_path.parent / f"eval_{args.split}"
    setup_logging(outdir)

    LOG.info("Checkpoint: %s", checkpoint_path)
    LOG.info("Output dir: %s", outdir)
    LOG.info("Split: %s", args.split)
    LOG.info("Loss usada para avaliacao: %s", loss_name)

    device = torch.device(args.device)
    dataset_dir = args.dataset_dir or config.get("dataset_dir", "")
    dataset_path = Path(dataset_dir)
    if not dataset_path.is_absolute():
        dataset_path = PROJECT_ROOT / dataset_path
    if args.dataset_contract == "causal-grid":
        if args.split == "confirmation" and not args.unlock_confirmation:
            raise RuntimeError("Confirmação 2022 bloqueada; use --unlock-confirmation somente após congelar a seleção")
        if args.split in ("final2019", "final2023"):
            if not args.frozen_protocol:
                raise RuntimeError("Avaliação final bloqueada: informe --frozen-protocol")
            frozen = json.loads(Path(args.frozen_protocol).read_text(encoding="utf-8"))
            if frozen.get("status") != "FROZEN":
                raise RuntimeError("Avaliação final bloqueada: protocolo ainda não está FROZEN")
        common = dict(
            cases_path=dataset_path / "cases.npy", dates_path=dataset_path / "dates.npy",
            masks_path=dataset_path / "masks.npz", input_steps=int(config.get("input_steps", 28)),
            output_steps=int(config.get("output_steps", 28)), lag_count=int(config.get("lag_count", 6)),
            dynamic_features_path=args.dynamic_features_path or config.get("dynamic_features_path") or None,
            dynamic_channels_path=args.dynamic_channels_path or config.get("dynamic_channels_path") or None,
            dynamic_cell_indices_path=args.dynamic_cell_indices_path or config.get("dynamic_cell_indices_path") or None,
            epidemiological_scaler_path=dataset_path / f"scaler_epi_lag{int(config.get('lag_count', 6))}.npz",
        )
        train_ds = CausalEpidemiologicalTensorDataset(anchor_indices=dataset_path / "train_anchor_indices.npy", **common)
        # Contratos finais novos armazenam explicitamente ``final2019``. O
        # fallback ``confirmation`` preserva a leitura dos artefatos legados
        # de desenvolvimento usados no experimento original de Natal.
        requested_anchors = dataset_path / f"{args.split}_anchor_indices.npy"
        artifact_split = (
            args.split
            if requested_anchors.is_file()
            else ("confirmation" if args.split == "final2019" else args.split)
        )
        eval_ds = CausalEpidemiologicalTensorDataset(anchor_indices=dataset_path / f"{artifact_split}_anchor_indices.npy", **common)
    elif (dataset_path / "train_features.npy").is_file():
        dataset_kwargs = {
            "dataset_dir": dataset_path,
            "input_steps": int(config.get("input_steps", 28)),
            "output_steps": int(config.get("output_steps", 28)),
        }
        train_ds = SpatiotemporalTensorDataset(split="train", **dataset_kwargs)
        eval_ds = SpatiotemporalTensorDataset(split=args.split, **dataset_kwargs)
    else:
        train_ds = RJDengueCleanDataset(split="train", target_mode="daily28", dataset_dir=dataset_path)
        eval_ds = RJDengueCleanDataset(split=args.split, target_mode="daily28", dataset_dir=dataset_path)
    loader = DataLoader(
        eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    observation_mask = (
        make_observation_mask(train_ds, device)
        if config.get("mask_policy") == "observation"
        else None
    )
    active_mask = observation_mask if observation_mask is not None else make_active_mask(train_ds, device)
    pos_weight_tensor = (
        compute_auto_pos_weight(
            train_ds,
            float(config.get("pos_weight", 0.0)),
            device,
            observation_mask,
            str(config.get("pos_weight_scope", "full-series")),
        )
        if loss_name == "hurdle_poisson"
        else None
    )
    occurrence_weight = float(config.get("occurrence_weight", 1.0))
    count_weight = float(config.get("count_weight", 1.0))
    occurrence_threshold = (
        float(args.occurrence_threshold)
        if args.occurrence_threshold >= 0.0
        else float(config.get("occurrence_threshold", 0.5))
    )

    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    LOG.info("Modelo: %s", model.__class__.__name__)
    LOG.info("Parametros treinaveis: %d", count_parameters(model))
    LOG.info("Occurrence threshold: %.6f", occurrence_threshold)

    acc_continuous = metric_accumulator()
    acc_rounded = metric_accumulator()
    losses: list[float] = []
    pred_chunks: list[np.ndarray] = []
    rounded_chunks: list[np.ndarray] = []
    target_chunks: list[np.ndarray] = []
    occurrence_chunks: list[np.ndarray] = []
    rate_chunks: list[np.ndarray] = []
    dispersion_chunks: list[np.ndarray] = []
    anchor_dates: list[str] = []

    for i, batch in enumerate(loader, start=1):
        x, target = to_model_tensors(batch, device)
        pred = model(x)
        assert_prediction_shape(pred, target)

        loss = compute_loss(
            pred, target, loss_name, occurrence_weight, count_weight,
            pos_weight_tensor, observation_mask,
        )
        losses.append(float(loss.detach().cpu()))

        pred_counts = pred_to_counts(pred, loss_name, occurrence_threshold)
        if isinstance(pred, dict) and "occ_logits" in pred:
            occurrence_chunks.append(
                torch.sigmoid(pred["occ_logits"]).squeeze(1).detach().cpu().numpy().astype(np.float32)
            )
            rate_chunks.append(
                torch.exp(pred["log_lambda"]).squeeze(1).detach().cpu().numpy().astype(np.float32)
            )
        elif isinstance(pred, dict) and "log_mu" in pred:
            rate_chunks.append(
                torch.exp(pred["log_mu"].clamp(max=20.0)).squeeze(1).detach().cpu().numpy().astype(np.float32)
            )
            dispersion_chunks.append(
                torch.nn.functional.softplus(pred["log_alpha"]).squeeze(1).detach().cpu().numpy().astype(np.float32)
            )
        pred_rounded = torch.round(pred_counts).clamp_min(0.0)
        update_metric_pair(acc_continuous, acc_rounded, pred_counts, target, active_mask)

        pred_chunks.append(pred_counts.squeeze(1).detach().cpu().numpy().astype(np.float32))
        rounded_chunks.append(pred_rounded.squeeze(1).detach().cpu().numpy().astype(np.int16))
        target_chunks.append(target.squeeze(1).detach().cpu().numpy().astype(np.float32))
        anchor_dates.extend([str(d) for d in batch["anchor_date"]])

        if args.max_batches > 0 and i >= args.max_batches:
            break

    metrics = finalize_metric_pair(acc_continuous, acc_rounded, args.split)
    metrics[f"{args.split}_loss"] = float(np.mean(losses)) if losses else float("nan")
    metrics["n_samples"] = int(sum(x.shape[0] for x in pred_chunks))
    metrics["checkpoint_epoch"] = int(checkpoint.get("epoch", -1))
    write_metrics(metrics, outdir, args.split)

    pred_arr = np.concatenate(pred_chunks, axis=0)
    rounded_arr = np.concatenate(rounded_chunks, axis=0)
    target_arr = np.concatenate(target_chunks, axis=0)
    arrays = dict(
        pred_counts=pred_arr,
        pred_rounded=rounded_arr,
        target=target_arr,
        anchor_dates=np.asarray(anchor_dates),
        horizons=np.arange(1, int(config.get("output_steps", 28)) + 1, dtype=np.int16),
    )
    if occurrence_chunks:
        occurrence_arr = np.concatenate(occurrence_chunks, axis=0)
        rate_arr = np.concatenate(rate_chunks, axis=0)
        arrays["occurrence_probability"] = occurrence_arr
        arrays["poisson_rate"] = rate_arr
        spatial_mask = active_mask.squeeze().detach().cpu().numpy().astype(bool)
        for horizon_index in [-1, *range(target_arr.shape[1])]:
            suffix = "all" if horizon_index == -1 else f"h{horizon_index + 1}"
            target_view = target_arr[:, :, spatial_mask] if horizon_index == -1 else target_arr[:, horizon_index, spatial_mask]
            probability_view = occurrence_arr[:, :, spatial_mask] if horizon_index == -1 else occurrence_arr[:, horizon_index, spatial_mask]
            rate_view = rate_arr[:, :, spatial_mask] if horizon_index == -1 else rate_arr[:, horizon_index, spatial_mask]
            labels = target_view > 0
            decisions = probability_view >= occurrence_threshold
            true_positive = int(np.logical_and(decisions, labels).sum())
            predicted_positive = int(decisions.sum())
            actual_positive = int(labels.sum())
            metrics[f"occurrence_precision_{suffix}"] = true_positive / max(predicted_positive, 1)
            metrics[f"occurrence_recall_{suffix}"] = true_positive / max(actual_positive, 1)
            metrics[f"occurrence_pr_auc_{suffix}"] = average_precision_binary(labels, probability_view)
            metrics[f"predicted_positive_fraction_{suffix}"] = float(decisions.mean())
            metrics[f"observed_positive_fraction_{suffix}"] = float(labels.mean())
            metrics[f"rate_mae_positive_{suffix}"] = float(
                np.mean(np.abs(rate_view[labels] - target_view[labels]))
            )
        write_metrics(metrics, outdir, args.split)
    elif dispersion_chunks:
        arrays["negative_binomial_mean"] = np.concatenate(rate_chunks, axis=0)
        arrays["negative_binomial_alpha"] = np.concatenate(dispersion_chunks, axis=0)
    np.savez_compressed(outdir / f"predictions_{args.split}.npz", **arrays)

    LOG.info("Amostras avaliadas: %d", metrics["n_samples"])
    LOG.info("%s_loss=%.6f", args.split, metrics[f"{args.split}_loss"])
    t_out = int(config.get("output_steps", 28))
    LOG.info("%s_mae_active=%.6f", args.split, metrics[f"{args.split}_mae_all{t_out}_activecells"])
    LOG.info("%s_rounded_mae_active=%.6f", args.split, metrics[f"{args.split}_rounded_mae_all{t_out}_activecells"])
    LOG.info("Predicoes salvas: %s", outdir / f"predictions_{args.split}.npz")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate STConvS2S E1 checkpoint")
    parser.add_argument("--checkpoint", required=True, help="Path para best.pt ou last.pt")
    parser.add_argument("--split", choices=["val", "test", "validation", "confirmation", "final2019", "final2023"], default="validation")
    parser.add_argument("--dataset-contract", choices=["legacy", "causal-grid"], default="causal-grid")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dataset-dir", default="", help="Opcional: sobrescreve dataset_dir do checkpoint")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--loss", default="", help="Opcional: sobrescreve a loss do checkpoint")
    parser.add_argument(
        "--occurrence-threshold",
        type=float,
        default=-1.0,
        help="Opcional para hurdle: sobrescreve threshold do checkpoint; -1 usa config",
    )
    parser.add_argument("--max-batches", type=int, default=0, help="0 = sem limite")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--dynamic-features-path", default="")
    parser.add_argument("--dynamic-channels-path", default="")
    parser.add_argument("--dynamic-cell-indices-path", default="")
    parser.add_argument("--unlock-confirmation", action="store_true")
    parser.add_argument("--frozen-protocol", default="")
    return parser.parse_args()


def main() -> int:
    evaluate_checkpoint(parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
