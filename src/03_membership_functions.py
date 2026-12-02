
"""
ASAMA 3
Uyelik Fonksiyonlarinin Tasarimi
ve Matematiksel Dogrulanmasi

Henuz nihai model secilmez.
"""

from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures" / "memberships"

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams["savefig.dpi"] = 300

# Sayisal durulastirma evreni
OUTPUT_GRID = np.linspace(3, 30, 1351)

# Tahminlerin calisma araligi
OUTPUT_MIN = 8.0
OUTPUT_MAX = 25.0

LABELS = {
    3: ["Az", "Orta", "Cok"],
    5: ["Cok Az", "Az", "Orta", "Cok", "Cok Fazla"]
}

OUTPUT_LABELS = {
    3: ["Kisa", "Orta", "Uzun"],
    5: ["Cok Kisa", "Kisa", "Orta", "Uzun", "Cok Uzun"]
}


# ==========================================
# 1. UCGEN UYELIK FONKSIYONU
# ==========================================

def triangle(values, a, b, c):

    values = np.asarray(values, dtype=float)

    assert a < b < c

    return np.maximum(
        0,
        np.minimum(
            (values - a) / (b - a),
            (c - values) / (c - b)
        )
    )


# ==========================================
# 2. GIRIS UYELIK FONKSIYONLARI
# ==========================================

def input_memberships(values, centers):

    values = np.atleast_1d(
        np.asarray(values, dtype=float)
    )

    centers = np.asarray(
        centers, dtype=float
    )

    assert np.all(np.diff(centers) > 0)

    values = np.clip(
        values,
        centers[0],
        centers[-1]
    )

    result = np.zeros(
        (len(values), len(centers))
    )

    for i in range(len(centers)):

        if i == 0:

            result[:, i] = np.interp(
                values,
                centers[:2],
                [1, 0],
                left=1,
                right=0
            )

        elif i == len(centers) - 1:

            result[:, i] = np.interp(
                values,
                centers[-2:],
                [0, 1],
                left=0,
                right=1
            )

        else:

            result[:, i] = triangle(
                values,
                centers[i-1],
                centers[i],
                centers[i+1]
            )

    return result


# ==========================================
# 3. EGITIM VERISINDEN MERKEZ OLUSTUR
# ==========================================

def quantile_centers(values, count, low, high):

    values = np.asarray(values, dtype=float)

    if count == 3:
        quantiles = [0.50]

    elif count == 5:
        quantiles = [0.25, 0.50, 0.75]

    else:
        raise ValueError("Kume sayisi 3 veya 5 olmali.")

    internal = np.quantile(
        values, quantiles
    )

    centers = np.r_[
        low,
        internal,
        high
    ].astype(float)

    # Esit merkezler olusursa
    # esiklerin sirali kalmasini sagla.

    if not np.all(np.diff(centers) > 0):

        centers = np.linspace(
            low, high, count
        )

    return centers


# ==========================================
# 4. GIRIS TASARIMLARI
# ==========================================

def create_input_design(
    train,
    own_count,
    design,
    use_other=True
):

    if design == "Quantile":

        own = quantile_centers(
            train["x4"],
            own_count,
            0,
            360
        )

        other = quantile_centers(
            train["Other_Traffic"],
            3,
            0,
            700
        )

    elif design == "Uniform":

        own = np.linspace(
            0, 360, own_count
        )

        other = np.linspace(
            0, 700, 3
        )

    elif design == "Traffic_Aware":

        if own_count == 3:

            own = np.array(
                [0, 180, 360],
                dtype=float
            )

        else:

            own = np.array(
                [0, 150, 200, 260, 360],
                dtype=float
            )

        other = np.array(
            [0, 430, 700],
            dtype=float
        )

    else:

        raise ValueError(
            f"Bilinmeyen tasarim: {design}"
        )

    return {
        "Own": own,
        "Other": other if use_other else None
    }


# ==========================================
# 5. CIKIS TASARIMLARI
# ==========================================

def create_output_design(name):

    designs = {

        "Symmetric_3": [
            [3, 8, 13],
            [9, 15, 21],
            [16, 23, 30]
        ],

        "Symmetric_5": [
            [4, 8, 12],
            [7, 11, 15],
            [10, 14, 18],
            [14, 18, 22],
            [19, 23, 27]
        ],

        "Symmetric_5_Wide": [
            [3, 8, 13],
            [6, 11, 16],
            [9, 14, 19],
            [13, 18, 23],
            [18, 23, 28]
        ]
    }

    if name not in designs:

        raise ValueError(
            f"Bilinmeyen cikis tasarimi: {name}"
        )

    params = np.array(
        designs[name],
        dtype=float
    )

    memberships = np.column_stack([
        triangle(OUTPUT_GRID, *p)
        for p in params
    ])

    return {
        "Parameters": params,
        "Centers": params[:, 1],
        "Memberships": memberships,
        "Labels": OUTPUT_LABELS[len(params)]
    }


# ==========================================
# 6. ADAY MODEL MIMARILERI
# ==========================================

def candidate_models():

    architectures = [
        ("Single_3", 3, False),
        ("Single_5", 5, False),
        ("Double_3x3", 3, True),
        ("Double_5x3", 5, True)
    ]

    input_designs = [
        "Uniform",
        "Quantile",
        "Traffic_Aware"
    ]

    output_designs = [
        "Symmetric_3",
        "Symmetric_5",
        "Symmetric_5_Wide"
    ]

    candidates = []

    for arch, input_name, output_name in product(
        architectures,
        input_designs,
        output_designs
    ):

        architecture, own_count, use_other = arch

        candidates.append({

            "Model_ID":
                f"{architecture}__"
                f"{input_name}__"
                f"{output_name}",

            "Architecture": architecture,

            "Own_Count": own_count,

            "Use_Other": use_other,

            "Input_Design": input_name,

            "Output_Design": output_name,

            "Output_Count":
                3 if output_name == "Symmetric_3"
                else 5,

            "Rule_Count":
                own_count * (3 if use_other else 1)
        })

    return candidates


# ==========================================
# 7. MATEMATIKSEL DENETIM
# ==========================================

def audit_input(centers):

    centers = np.asarray(
        centers, dtype=float
    )

    grid = np.linspace(
        centers[0],
        centers[-1],
        2001
    )

    mu = input_memberships(
        grid, centers
    )

    assert np.isfinite(mu).all()

    assert np.all(mu >= 0)
    assert np.all(mu <= 1)

    # Her noktada en az bir kume aktif.

    assert np.all(
        mu.max(axis=1) > 0
    )

    # Uyelik dereceleri toplami 1.

    assert np.allclose(
        mu.sum(axis=1),
        1
    )

    # En fazla iki komsu kume aktif.

    assert (
        (mu > 0).sum(axis=1).max() <= 2
    )

    # Her kume kendi merkezinde 1 olmali.

    at_centers = input_memberships(
        centers, centers
    )

    assert np.allclose(
        at_centers,
        np.eye(len(centers))
    )


def audit_output(name):

    design = create_output_design(name)

    params = design["Parameters"]
    mfs = design["Memberships"]

    assert np.isfinite(mfs).all()
    assert np.all(mfs >= 0)
    assert np.all(mfs <= 1)

    physical_mask = (
        (OUTPUT_GRID >= OUTPUT_MIN)
        & (OUTPUT_GRID <= OUTPUT_MAX)
    )

    # Hedef araliginda uyelik boslugu yok.

    assert np.all(
        mfs[physical_mask].max(axis=1) > 0
    )

    records = []

    for k, (a, b, c) in enumerate(params):

        assert np.isclose(
            b - a,
            c - b
        )

        mf = mfs[:, k]

        area = np.trapezoid(
            mf,
            OUTPUT_GRID
        )

        centroid = (
            np.trapezoid(
                OUTPUT_GRID * mf,
                OUTPUT_GRID
            ) / area
        )

        assert np.isclose(
            centroid,
            b,
            atol=1e-6
        )

        # Farkli atesleme seviyelerinde
        # simetrinin korunmasi.

        for alpha in [0.1, 0.25, 0.5, 0.75, 1]:

            clipped = np.minimum(
                alpha, mf
            )

            clipped_centroid = (
                np.trapezoid(
                    OUTPUT_GRID * clipped,
                    OUTPUT_GRID
                )
                / np.trapezoid(
                    clipped,
                    OUTPUT_GRID
                )
            )

            assert np.isclose(
                clipped_centroid,
                b,
                atol=1e-6
            )

        records.append({

            "Design": name,

            "Output_Set": design["Labels"][k],

            "Left": a,
            "Center": b,
            "Right": c,

            "Area": area,
            "Centroid": centroid,

            "Centroid_Error":
                abs(centroid - b),

            "Symmetry_Check": True,

            "Coverage_Check": True
        })

    return records


# ==========================================
# 8. GRAFIK FONKSIYONLARI
# ==========================================

def plot_input(centers, title, filename):

    grid = np.linspace(
        centers[0],
        centers[-1],
        2001
    )

    mu = input_memberships(
        grid, centers
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    for k, label in enumerate(
        LABELS[len(centers)]
    ):

        ax.plot(
            grid,
            mu[:, k],
            linewidth=2,
            label=label
        )

    ax.set_title(title)
    ax.set_xlabel("Arac/saat")
    ax.set_ylabel("Uyelik derecesi")
    ax.set_xticks(centers)
    ax.set_ylim(0, 1.08)
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename
    )

    plt.close(fig)


def plot_output(name):

    design = create_output_design(name)

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    for k, label in enumerate(
        design["Labels"]
    ):

        ax.plot(
            OUTPUT_GRID,
            design["Memberships"][:, k],
            linewidth=2,
            label=label
        )

    ax.axvspan(
        OUTPUT_MIN,
        OUTPUT_MAX,
        color="gray",
        alpha=0.08
    )

    ax.set_title(name)
    ax.set_xlabel("Yesil sure (s)")
    ax.set_ylabel("Uyelik derecesi")
    ax.set_ylim(0, 1.08)
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"{name}.png"
    )

    plt.close(fig)


# ==========================================
# 9. ASAMA 3 ANA PROGRAM
# ==========================================

def main():

    df = pd.read_csv(
        ROOT / "data" / "VehicleArrivals.csv"
    )

    df["Other_Traffic"] = (
        df["x1"] + df["x2"] + df["x3"]
    )

    # Yalnizca gorsellestirme ve fonksiyon
    # denetimi icin ilk ic egitim kati.

    splits = pd.read_csv(
        RESULTS / "11_inner_splits.csv"
    )

    indices = splits.loc[

        (splits["Outer_Fold"] == 1)
        & (splits["Inner_Fold"] == 1)
        & (splits["Split"] == "Training"),

        "Row_Index"

    ].to_numpy(dtype=int)

    train = df.iloc[indices].copy()

    assert len(train) > 0

    candidates = candidate_models()

    pd.DataFrame(candidates).to_csv(
        RESULTS / "19_candidate_mamdani_models.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("=" * 70)
    print("ADAY MAMDANI MODELLERI")
    print("=" * 70)

    print("Toplam aday:", len(candidates))

    print(
        pd.DataFrame(candidates)
        .groupby("Architecture")
        .size()
    )

    input_records = []

    print("\nGIRIS UYELIK FONKSIYONLARI")

    for name in [
        "Uniform",
        "Quantile",
        "Traffic_Aware"
    ]:

        for count in [3, 5]:

            design = create_input_design(
                train,
                own_count=count,
                design=name
            )

            for variable, centers in design.items():

                audit_input(centers)

                print(
                    f"{name} | {variable} | "
                    f"{len(centers)} kume | "
                    f"{np.round(centers, 2)}"
                )

                input_records.append({

                    "Design": name,

                    "Own_Count": count,

                    "Variable": variable,

                    "Centers": ",".join(
                        map(str, centers)
                    ),

                    "Coverage_Check": True,

                    "Partition_Check": True
                })

                plot_input(
                    centers,
                    f"{name} - {variable}",
                    f"{name}_{variable}_{count}.png"
                )

    pd.DataFrame(input_records).to_csv(
        RESULTS / "20_input_membership_audit.csv",
        index=False,
        encoding="utf-8-sig"
    )

    output_records = []

    for name in [
        "Symmetric_3",
        "Symmetric_5",
        "Symmetric_5_Wide"
    ]:

        output_records.extend(
            audit_output(name)
        )

        plot_output(name)

    output_df = pd.DataFrame(
        output_records
    )

    output_df.to_csv(
        RESULTS / "21_output_membership_audit.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nCIKIS UYELIK DENETIMI")

    print(
        output_df.round(6)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("ASAMA 3 TAMAMLANDI")
    print("=" * 70)

    print("Giris kapsama kontrolu: BASARILI")
    print("Uyelik derecesi kontrolu: BASARILI")
    print("Cikis kapsama kontrolu: BASARILI")
    print("Simetri kontrolu: BASARILI")
    print("Centroid kontrolu: BASARILI")

    print(
        "\nHenuz kural tabani olusturulmadi."
    )

    print(
        "Henuz performansa gore model secilmedi."
    )

    print(
        "Aday model sayisi:",
        len(candidates)
    )

    print("\nTablolar:", RESULTS)
    print("Grafikler:", FIGURES)


if __name__ == "__main__":

    main()
