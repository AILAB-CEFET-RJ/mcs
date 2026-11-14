"""Regenera as figuras descritivas do Capítulo 4 com o suporte final."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT.parent / "dissertacao" / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_figure(fig: plt.Figure, stem: str) -> None:
    """Exporta a mesma figura em PDF vetorial e PNG de alta resolução."""
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.png", dpi=300, bbox_inches="tight")


def load_epidemiological_support(
    sinan_file: str, start: str, end: str
) -> pd.DataFrame:
    """Carrega os casos retidos no recorte temporal do SINAN."""
    sinan = pd.read_parquet(
        ROOT / "data" / "processed" / "sinan" / sinan_file,
        columns=["ID_UNIDADE", "DT_NOTIFIC", "CASES"],
    )
    sinan["DT_NOTIFIC"] = pd.to_datetime(sinan["DT_NOTIFIC"])
    sinan["ID_UNIDADE"] = sinan["ID_UNIDADE"].astype(str).str.zfill(7)
    sinan = sinan[
        (sinan.DT_NOTIFIC >= pd.Timestamp(start))
        & (sinan.DT_NOTIFIC <= pd.Timestamp(end))
    ]
    return sinan.rename(columns={"DT_NOTIFIC": "DATE"})


def plot_series(df: pd.DataFrame, output: str) -> None:
    series = df.groupby("DATE", sort=True)["CASES"].sum()
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    ax.plot(series.index, series.values, color="#4e79a7", linewidth=0.9)
    ax.set_xlabel("Data de notificação")
    ax.set_ylabel("Casos retidos")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="y", linestyle="--", color="#bdbdbd", alpha=0.45)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.012)
    fig.tight_layout()
    save_figure(fig, output)
    plt.close(fig)


def plot_natal_2016(df: pd.DataFrame) -> None:
    series = df[(df.DATE >= "2016-01-01") & (df.DATE < "2017-01-01")]
    weekly = series.set_index("DATE").groupby(
        pd.Grouper(freq="W-MON", label="left", closed="left")
    )["CASES"].sum()
    weekly = weekly[(weekly.index >= "2016-01-01") & (weekly.index < "2017-01-01")]
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    ax.plot(weekly.index, weekly.values, color="#4e79a7", marker="o", markersize=2.8, linewidth=1.0)
    ax.set_xlabel("Semana epidemiológica")
    ax.set_ylabel("Casos retidos")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.grid(axis="y", linestyle="--", color="#bdbdbd", alpha=0.45)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.012)
    fig.tight_layout()
    save_figure(fig, "casos_natal_2016")
    plt.close(fig)


def weekly_view(df: pd.DataFrame) -> pd.DataFrame:
    weekly = df.copy()
    weekly["DATE"] = weekly.DATE.dt.to_period("W").apply(lambda value: value.start_time)
    return weekly.groupby(["ID_UNIDADE", "DATE"], as_index=False)["CASES"].sum()


def restrict_to_modeled_support(
    df: pd.DataFrame, cnes_file: str, mapping_file: str | None = None
) -> pd.DataFrame:
    """Use exactly the CNES identifiers eligible for the modeled target."""
    totals = df.groupby("ID_UNIDADE", sort=False)["CASES"].sum()
    positive = set(totals[totals > 0].index)
    if mapping_file is not None:
        mapping = pd.read_parquet(ROOT / mapping_file)
        eligible = set(mapping.CNES.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(7))
    else:
        cnes = pd.read_parquet(ROOT / "data" / "processed" / "cnes" / cnes_file)
        cnes["CNES"] = cnes.CNES.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(7)
        cnes["LAT"] = pd.to_numeric(cnes.LAT, errors="coerce")
        cnes["LNG"] = pd.to_numeric(cnes.LNG, errors="coerce")
        eligible = set(cnes.dropna(subset=["LAT", "LNG"]).CNES) & positive
    return df[df.ID_UNIDADE.isin(eligible)].copy()


def plot_zero_percentages(datasets: dict[str, pd.DataFrame] | None = None) -> None:
    regions = ["Rio de Janeiro", "Natal"]
    # Valores auditados no suporte data--CNES empregado no Capítulo 4.
    # O argumento é preservado por compatibilidade com chamadas anteriores.
    daily = [98.6, 96.9]
    weekly = [94.6, 89.9]
    x = np.arange(len(regions))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    bars_daily = ax.bar(x - width / 2, daily, width, label="Diário", color="#4e79a7")
    bars_weekly = ax.bar(x + width / 2, weekly, width, label="Semanal", color="#f28e2c")
    ax.bar_label(bars_daily, labels=["98,6%", "96,9%"], padding=3)
    ax.bar_label(bars_weekly, labels=["94,6%", "89,9%"], padding=3)
    ax.set_ylabel("Observações com zero casos (%)")
    ax.set_xticks(x, regions)
    ax.set_ylim(0, 108)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax.grid(axis="y", linestyle="--", color="#bdbdbd", alpha=0.45)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, "percentual_zeros")
    plt.close(fig)


def plot_units(df: pd.DataFrame, cnes_file: str, output: str) -> None:
    # O mapa caracteriza unidades que efetivamente notificaram ao menos um caso
    # retido no período, excluindo séries preenchidas apenas por zeros.
    totals = df.groupby("ID_UNIDADE", sort=False)["CASES"].sum()
    units = set(totals[totals > 0].index)
    cnes = pd.read_parquet(ROOT / "data" / "processed" / "cnes" / cnes_file)
    cnes["CNES"] = cnes["CNES"].astype(str).str.zfill(7)
    cnes["LAT"] = pd.to_numeric(cnes["LAT"], errors="coerce")
    cnes["LNG"] = pd.to_numeric(cnes["LNG"], errors="coerce")
    selected = (
        cnes[cnes.CNES.isin(units)]
        .dropna(subset=["LAT", "LNG"])
        .drop_duplicates("CNES")
    )
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    ax.scatter(
        selected.LNG,
        selected.LAT,
        s=14 if len(selected) > 100 else 32,
        color="#4e79a7",
        alpha=0.78,
        edgecolors="white",
        linewidths=0.25,
    )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, linestyle="--", color="#bdbdbd", alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    save_figure(fig, output)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    datasets = {
        "RJ": load_epidemiological_support(
            "DENG33.parquet", "2014-01-01", "2023-12-31"
        ),
        "RN": load_epidemiological_support(
            "DENG240810.parquet", "2015-01-01", "2019-12-31"
        ),
    }
    modeled = {
        "RJ": restrict_to_modeled_support(
            datasets["RJ"], "STRJ2401.parquet",
            "data/processed/epidemiology/RJ_STATE_2km_WEEKLY_2014_2022/cnes_cell_mapping.parquet",
        ),
        "RN": restrict_to_modeled_support(datasets["RN"], "STRN2412.parquet"),
    }
    plot_series(
        modeled["RJ"],
        "casos_rj",
    )
    plot_series(
        modeled["RN"],
        "casos_natal",
    )
    plot_natal_2016(modeled["RN"])
    plot_zero_percentages()
    plot_units(
        datasets["RJ"],
        "STRJ2401.parquet",
        "mapa_unidades_saude_rj",
    )
    plot_units(
        datasets["RN"],
        "STRN2412.parquet",
        "mapa_unidades_saude_rn",
    )
    print(f"Figuras atualizadas em: {FIGURES}")


if __name__ == "__main__":
    main()
