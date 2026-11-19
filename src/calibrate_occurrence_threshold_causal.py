#!/usr/bin/env python3
"""Select Bernoulli–Poisson occurrence threshold on causal-grid validation only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "arboseer" / "src"))
from data.causal_epidemiological_dataset import CausalEpidemiologicalTensorDataset  # noqa: E402
from eval_stconv_s2s_e1 import build_model  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configured_path(value: str | None, fallback: Path) -> Path:
    path = Path(value) if value else fallback
    return path if path.is_absolute() else ROOT / path


def evaluation_horizons(frequency: str, output_steps: int) -> list[int]:
    if frequency == "daily":
        expected = [1, 7, 14, 21, 28]
    elif frequency == "weekly":
        expected = [1, 2, 3, 4]
    else:
        raise ValueError(f"Frequência tensorial não suportada: {frequency!r}")
    if output_steps != expected[-1]:
        raise ValueError(
            f"Contrato {frequency} incompatível: output_steps={output_steps}, "
            f"esperado={expected[-1]}"
        )
    return expected


def horizon_metrics(
    estimate: np.ndarray,
    target: np.ndarray,
    observation: np.ndarray,
    horizons: list[int],
) -> dict:
    metrics = {}
    for horizon in horizons:
        index = horizon - 1
        error = estimate[:, index][:, observation] - target[:, index][:, observation]
        metrics[f"mae_h{horizon}"] = float(np.abs(error).mean())
        metrics[f"rmse_h{horizon}"] = float(np.sqrt(np.square(error).mean()))
        metrics[f"bias_h{horizon}"] = float(error.mean())
    return metrics


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--save-raw-outputs", action="store_true",
        help="preserva p, lambda e alvo da validação para calibração pós-processada",
    )
    p.add_argument("--thresholds", default="0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95")
    args = p.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    cfg = checkpoint["config"]
    if cfg.get("dataset_contract") != "causal-grid" or cfg.get("loss") != "hurdle_poisson":
        raise ValueError("É necessário checkpoint Bernoulli–Poisson do contrato causal-grid")
    checkpoint_metric = checkpoint.get("checkpoint_metric") or cfg.get("checkpoint_metric")
    if checkpoint_metric != "val_mae_h1_observedcells":
        raise RuntimeError(
            "Critério do checkpoint incompatível: esperado val_mae_h1_observedcells, "
            f"recebido {checkpoint_metric!r}"
        )
    epi = configured_path(cfg.get("epidemiology_dir"), ROOT / "missing_epidemiology_dir")
    calibration = configured_path(cfg.get("calibration_dir"), epi)
    cases_path, dates_path = epi / "cases.npy", epi / "dates.npy"
    dynamic_indices = configured_path(cfg.get("dynamic_cell_indices_path"), epi / "dynamic_cell_indices.npy")
    dynamic_features = configured_path(cfg.get("dynamic_features_path"), epi / "missing_dynamic_features.npy")
    dynamic_channels = configured_path(cfg.get("dynamic_channels_path"), epi / "missing_dynamic_channels.json")
    required = [cases_path, dates_path, epi / "masks.npz",
                calibration / "validation_anchor_indices.npy",
                calibration / f"scaler_epi_lag{cfg['lag_count']}.npz", dynamic_indices,
                dynamic_features, dynamic_channels, epi / "manifest.json"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Contrato tensorial V2 incompleto:\n" + "\n".join(missing))
    manifest = json.loads((epi / "manifest.json").read_text(encoding="utf-8"))
    output_steps = int(cfg.get("output_steps", 0))
    if manifest.get("purpose") != "development" or int(manifest.get("output_steps", 0)) != output_steps:
        raise RuntimeError("Manifesto de desenvolvimento incompatível com o checkpoint")
    horizons = evaluation_horizons(str(manifest.get("frequency", "")).lower(), output_steps)
    dates = np.load(dates_path)
    anchors = np.load(calibration / "validation_anchor_indices.npy").astype(np.int64)
    target_indices = anchors[:, None] + np.arange(1, output_steps + 1, dtype=np.int64)[None, :]
    if target_indices.size == 0 or target_indices.max() >= len(dates):
        raise RuntimeError("Âncoras de validação vazias ou fora do eixo temporal")
    target_years = dates[target_indices].astype("datetime64[Y]").astype(int) + 1970
    validation_years = sorted(np.unique(target_years).tolist())
    if len(validation_years) != 1:
        raise RuntimeError(f"Firewall violado: validation contém anos {validation_years}")
    validation_year = int(validation_years[0])
    ds = CausalEpidemiologicalTensorDataset(
        cases_path=cases_path, dates_path=dates_path,
        masks_path=epi / "masks.npz", anchor_indices=calibration / "validation_anchor_indices.npy",
        input_steps=cfg["input_steps"], output_steps=cfg["output_steps"], lag_count=cfg["lag_count"],
        dynamic_features_path=dynamic_features,
        dynamic_channels_path=dynamic_channels,
        dynamic_cell_indices_path=dynamic_indices,
        epidemiological_scaler_path=calibration / f"scaler_epi_lag{cfg['lag_count']}.npz",
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    device = torch.device(args.device)
    model = build_model(cfg).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    probs, rates, targets = [], [], []
    with torch.no_grad():
        for batch in loader:
            x = batch["X"].to(device=device, dtype=torch.float32).permute(0, 2, 1, 3, 4)
            pred = model(x)
            probs.append(torch.sigmoid(pred["occ_logits"]).squeeze(1).cpu().numpy())
            rates.append(torch.exp(pred["log_lambda"]).squeeze(1).cpu().numpy())
            targets.append(batch["Y"].numpy())
    probability, rate, target = map(lambda chunks: np.concatenate(chunks), (probs, rates, targets))
    if probability.shape != target.shape or rate.shape != target.shape or probability.shape[1] != output_steps:
        raise RuntimeError(
            f"Contrato de saída inválido: probability={probability.shape}, rate={rate.shape}, target={target.shape}"
        )
    if not (np.isfinite(probability).all() and np.isfinite(rate).all() and np.isfinite(target).all()):
        raise RuntimeError("Predições ou alvos não finitos durante calibração")
    if not np.any(ds.observation_mask):
        raise RuntimeError("Máscara de observação vazia")
    thresholds = [float(v) for v in args.thresholds.split(",") if v.strip()]
    if not thresholds or len(set(thresholds)) != len(thresholds) or any(v <= 0 or v >= 1 for v in thresholds):
        raise ValueError("Thresholds devem ser únicos e pertencer ao intervalo aberto (0,1)")
    rows = []
    for threshold in thresholds:
        estimate = np.where(probability >= threshold, rate, 0.0)
        rows.append({
            "threshold": threshold,
            **horizon_metrics(estimate, target, ds.observation_mask, horizons),
        })
    best = min(rows, key=lambda row: (row["mae_h1"], row["rmse_h1"], row["threshold"]))
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    if args.save_raw_outputs:
        np.savez_compressed(
            out / "validation_raw_outputs.npz",
            occurrence_probability=probability.astype(np.float32),
            poisson_rate=rate.astype(np.float32),
            target=target.astype(np.float32),
            observation_mask=ds.observation_mask.astype(bool),
            anchor_indices=anchors,
            anchor_dates=dates[anchors],
            horizons=np.asarray(horizons, dtype=np.int64),
        )
    with (out / "threshold_sweep.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    checkpoint_path = Path(args.checkpoint).resolve()
    payload = {**best, "split": "validation", "validation_year": validation_year,
               "selection_metric": "mae_h1", "tie_break": ["rmse_h1", "lower_threshold"],
               "secondary_metrics": [f"{metric}_h{h}" for h in horizons
                                     for metric in ("mae", "rmse", "bias") if not (metric == "mae" and h == 1)],
               "checkpoint_metric": checkpoint_metric, "checkpoint": str(checkpoint_path),
               "checkpoint_metric_value": checkpoint.get("checkpoint_metric_value"),
               "checkpoint_epoch": checkpoint.get("epoch"),
               "checkpoint_sha256": sha256(checkpoint_path), "samples": len(ds),
               "metric_scope": "continuous predicted counts on observation-mask cells",
               "threshold_candidates": thresholds,
               "tensor_manifest": str((epi / "manifest.json").resolve()),
               "dynamic_cell_indices_path": str(dynamic_indices.resolve()),
               "evaluation_horizons": horizons,
               "confirmation_loaded": False, "final_test_loaded": False}
    (out / "best_threshold.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
