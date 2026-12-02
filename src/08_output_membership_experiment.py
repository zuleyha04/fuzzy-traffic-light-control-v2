
"""
ASAMA 8
Cikis Uyelik Fonksiyonlarinin Karsilastirilmasi

A: Mevcut simetrik ucgen
B: 25 merkezli simetrik ucgen
C: Sag omuz tipi

Mevcut model dosyalari degistirilmez.
"""

from pathlib import Path
from importlib import import_module
from unittest.mock import patch

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

mf = import_module("03_membership_functions")
rg = import_module("04_rule_generation")

ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results" / "output_experiment"
FIGURES = ROOT / "figures" / "output_experiment"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

GRID = mf.OUTPUT_GRID

DESIGNS = [
    "A_Original",
    "B_Triangle25",
    "C_RightShoulder"
]

original_output = mf.create_output_design


# ==========================================
# 1. CIKIS UYELIK FONKSIYONLARI
# ==========================================

def create_output(name):

    output = original_output(
        "Symmetric_5_Wide"
    )

    params = output["Parameters"].copy()
    memberships = output["Memberships"].copy()

    if name == "B_Triangle25":

        params[-1] = [20, 25, 30]

        memberships[:, -1] = mf.triangle(
            GRID, 20, 25, 30
        )

    elif name == "C_RightShoulder":

        params[-1] = [18, 23, 30]

        memberships[:, -1] = np.clip(
            (GRID - 18) / 5,
            0,
            1
        )

    elif name != "A_Original":

        raise ValueError(name)

    # Gercek agirlik merkezleri.
    # Sag omuzda tepe noktasi ve
    # centroid ayni olmayabilir.

    centers = np.array([

        np.trapezoid(
            GRID * memberships[:, k],
            GRID
        ) / np.trapezoid(
            memberships[:, k],
            GRID
        )

        for k in range(5)
    ])

    return {

        "Parameters": params,

        "Memberships": memberships,

        "Centers": centers,

        "Labels": output["Labels"],

        "Last_Shape":
            "Right_Shoulder"
            if name == "C_RightShoulder"
            else "Triangle"
    }


# ==========================================
# 2. VERIDEN KURAL OLUSTURMA
# ==========================================

def build_model(train, design):

    candidate = {

        "Model_ID": design,

        "Architecture": "Double_5x3",

        "Own_Count": 5,

        "Use_Other": True,

        "Input_Design": "Traffic_Aware",

        "Output_Design": design,

        "Output_Count": 5,

        "Rule_Count": 15
    }

    # Mevcut kural olusturma algoritmasini
    # gecici olarak yeni cikis tasarimiyla
    # calistir. Kaynak dosyalar degismez.

    with patch.object(
        mf,
        "create_output_design",
        side_effect=create_output
    ):

        model = rg.generate_rules(
            train,
            candidate
        )

    return model


# ==========================================
# 3. MAMDANI MIN-MAX CENTROID
# ==========================================

def predict(model, own, other):

    own = np.asarray(own, dtype=float).ravel()
    other = np.asarray(other, dtype=float).ravel()

    assert len(own) == len(other)

    own_mu = mf.input_memberships(
        own,
        model["Own_Centers"]
    )

    other_mu = mf.input_memberships(
        other,
        model["Other_Centers"]
    )

    matrix = model["Rule_Matrix"]

    output_mfs = model[
        "Output_Design"
    ]["Memberships"]

    predictions = []

    for start in range(0, len(own), 128):

        stop = min(start + 128, len(own))

        size = stop - start

        heights = np.zeros((size, 5))

        for i in range(5):

            for j in range(3):

                alpha = np.minimum(

                    own_mu[start:stop, i],

                    other_mu[start:stop, j]
                )

                k = matrix[i, j]

                heights[:, k] = np.maximum(
                    heights[:, k],
                    alpha
                )

        aggregated = np.zeros(
            (size, len(GRID))
        )

        for k in range(5):

            clipped = np.minimum(

                heights[:, k, None],

                output_mfs[None, :, k]
            )

            aggregated = np.maximum(
                aggregated,
                clipped
            )

        areas = np.trapezoid(
            aggregated,
            GRID,
            axis=1
        )

        assert np.all(areas > 0)

        moments = np.trapezoid(
            aggregated * GRID,
            GRID,
            axis=1
        )

        predictions.extend(
            moments / areas
        )

    predictions = np.asarray(predictions)

    assert np.isfinite(predictions).all()

    # Bilerek 25 saniyede kirpma yapilmiyor.
    # Tasarimin gercek cikis kapasitesi olculuyor.

    return predictions


def predict_df(model, data):

    return predict(

        model,

        data["x4"],

        data["Other_Traffic"]
    )


# ==========================================
# 4. PERFORMANS OLCUTLERI
# ==========================================

def metrics(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    errors = np.abs(actual - predicted)

    high = actual >= 16

    return {

        "Samples": len(actual),

        "R2": r2_score(
            actual, predicted
        ),

        "MAE": mean_absolute_error(
            actual, predicted
        ),

        "RMSE": np.sqrt(
            mean_squared_error(
                actual, predicted
            )
        ),

        "High_Samples": int(high.sum()),

        "High_MAE":
            errors[high].mean()
            if high.any() else np.nan,

        "High_Bias":
            (actual[high] - predicted[high]).mean()
            if high.any() else np.nan,

        "Max_Error": errors.max(),

        "Within_1s_Percent":
            100 * (errors <= 1).mean()
    }


# ==========================================
# 5. KONTROL YUZEYI DENETIMI
# ==========================================

def surface_audit(model):

    x = np.unique(np.r_[

        np.linspace(0, 360, 101),

        model["Own_Centers"]
    ])

    o = np.unique(np.r_[

        np.linspace(0, 700, 101),

        model["Other_Centers"]
    ])

    X, Y = np.meshgrid(x, o)

    Z = predict(

        model,

        X.ravel(),

        Y.ravel()

    ).reshape(X.shape)

    dx = np.diff(Z, axis=1)
    dy = np.diff(Z, axis=0)

    return {

        "Grid_Points": Z.size,

        "NaN_Count": int(np.isnan(Z).sum()),

        "Minimum": Z.min(),

        "Maximum": Z.max(),

        "Above_25_Count":
            int((Z > 25 + 1e-6).sum()),

        "Below_8_Count":
            int((Z < 8 - 1e-6).sum()),

        "Own_Decreasing_Percent":
            100 * (dx < -1e-6).mean(),

        "Other_Decreasing_Percent":
            100 * (dy < -1e-6).mean(),

        "Own_Max_Decrease":
            max(0.0, -dx.min()),

        "Other_Max_Decrease":
            max(0.0, -dy.min()),

        "Used_Output_Sets":
            np.unique(
                model["Rule_Matrix"]
            ).size,

        "K15_Output":
            model["Output_Design"]["Labels"][
                model["Rule_Matrix"][4, 2]
            ]
    }


# ==========================================
# 6. AYNI DIS CV KATLARINDA KARSIlastirma
# ==========================================

def main():

    df = rg.load_data()

    splits = pd.read_csv(
        ROOT / "results" / "10_outer_splits.csv"
    )

    fold_results = []
    predictions = []
    final_results = []
    final_rules = []

    print("=" * 75)
    print("CIKIS TASARIMI DENEYI")
    print("=" * 75)

    for design in DESIGNS:

        print("\nTasarim:", design)

        for fold in range(1, 6):

            current = splits.loc[
                splits["Outer_Fold"] == fold
            ]

            train_idx = current.loc[

                current["Split"] == "Development",

                "Row_Index"

            ].to_numpy(dtype=int)

            test_idx = current.loc[

                current["Split"] == "Evaluation",

                "Row_Index"

            ].to_numpy(dtype=int)

            train = df.iloc[train_idx]
            test = df.iloc[test_idx]

            assert set(
                train["x4"]
            ).isdisjoint(
                set(test["x4"])
            )

            model = build_model(
                train, design
            )

            predicted = predict_df(
                model, test
            )

            scores = metrics(
                test["y4"],
                predicted
            )

            fold_results.append({

                "Design": design,

                "Fold": fold,

                **scores
            })

            print(

                f"Kat {fold}: "

                f"RMSE={scores['RMSE']:.6f} | "

                f"MAE={scores['MAE']:.6f}"
            )

            for idx, prediction in zip(
                test_idx, predicted
            ):

                predictions.append({

                    "Design": design,

                    "Fold": fold,

                    "Row_Index": idx,

                    "Actual": df.iloc[idx]["y4"],

                    "Predicted": prediction
                })

        # Tum veriyle olusturulan model
        # yalnizca yapisal denetim icindir.

        final_model = build_model(
            df, design
        )

        audit = surface_audit(
            final_model
        )

        final_results.append({

            "Design": design,

            "Last_Set_Centroid":
                final_model[
                    "Output_Design"
                ]["Centers"][-1],

            **audit
        })

        rules = final_model["Rules"].copy()

        rules.insert(0, "Design", design)

        final_rules.append(rules)

        print("\nTam veri kural matrisi:")

        print(
            rg.rule_table(final_model)
            .to_string()
        )

    # --------------------------------------
    # 7. GENEL PERFORMANS OZETI
    # --------------------------------------

    predictions_df = pd.DataFrame(
        predictions
    )

    summary = []

    for name, group in predictions_df.groupby(
        "Design"
    ):

        assert len(group) == len(df)

        assert (
            group["Row_Index"].nunique()
            == len(df)
        )

        summary.append({

            "Design": name,

            **metrics(

                group["Actual"],

                group["Predicted"]
            )
        })

    summary_df = pd.DataFrame(
        summary
    ).sort_values("RMSE")

    audit_df = pd.DataFrame(
        final_results
    )

    # Mevcut modelin onceki sonuclarini
    # tekrar urettigimizi kontrol et.

    old = pd.read_csv(

        ROOT / "results" / "evaluation"
        / "37_mamdani_oof_predictions.csv"
    )

    old = old.loc[

        old["Model"] == "Best_Double"

    ].sort_values("Row_Index")

    baseline = predictions_df.loc[

        predictions_df["Design"]
        == "A_Original"

    ].sort_values("Row_Index")

    assert np.array_equal(
        old["Row_Index"].to_numpy(),
        baseline["Row_Index"].to_numpy()
    )

    baseline_difference = np.max(

        np.abs(

            old["Predicted"].to_numpy()

            - baseline["Predicted"].to_numpy()
        )
    )

    print(
        "\nEski modelle maksimum fark:",
        baseline_difference
    )

    assert baseline_difference < 1e-6

    print("\nMEVCUT MODEL DOGRULAMASI: BASARILI")

    print("\n" + "=" * 75)
    print("GENEL DIS CV PERFORMANSI")
    print("=" * 75)

    print(
        summary_df.round(6)
        .to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("KONTROL YUZEYI VE CIKIS KAPASITESI")
    print("=" * 75)

    print(
        audit_df.round(6)
        .to_string(index=False)
    )

    # --------------------------------------
    # 8. SONUCLARI KAYDET
    # --------------------------------------

    tables = {

        "64_output_design_performance.csv":
            summary_df,

        "65_output_design_surface_audit.csv":
            audit_df,

        "66_output_design_predictions.csv":
            predictions_df,

        "67_output_design_fold_results.csv":
            pd.DataFrame(fold_results),

        "68_output_design_rules.csv":
            pd.concat(
                final_rules,
                ignore_index=True
            )
    }

    for filename, table in tables.items():

        table.to_csv(

            RESULTS / filename,

            index=False,

            encoding="utf-8-sig"
        )

    # --------------------------------------
    # 9. GRAFIKLER
    # --------------------------------------

    fig, axes = plt.subplots(
        3, 1,
        figsize=(10, 12)
    )

    for ax, design in zip(axes, DESIGNS):

        output = create_output(design)

        for k, label in enumerate(
            output["Labels"]
        ):

            ax.plot(

                GRID,

                output["Memberships"][:, k],

                linewidth=2,

                label=label
            )

        ax.axvline(

            output["Centers"][-1],

            color="black",

            linestyle="--",

            label="Son kume centroid"
        )

        ax.set_title(design)

        ax.set_ylabel("Uyelik derecesi")

        ax.set_ylim(0, 1.08)

        ax.legend()

        ax.grid(alpha=0.2)

    axes[-1].set_xlabel("Yesil sure (s)")

    fig.tight_layout()

    fig.savefig(

        FIGURES / "01_output_designs.png",

        dpi=300
    )

    plt.close(fig)

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    summary_df.set_index("Design")[
        ["MAE", "RMSE", "High_MAE"]
    ].plot(
        kind="bar",
        ax=ax
    )

    ax.set_ylabel("Hata (s)")

    ax.set_title(
        "Cikis Tasarimlarinin Karsilastirilmasi"
    )

    ax.tick_params(
        axis="x",
        rotation=0
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    fig.tight_layout()

    fig.savefig(

        FIGURES / "02_performance_comparison.png",

        dpi=300
    )

    plt.close(fig)

    print("\n" + "=" * 75)
    print("CIKIS TASARIMI DENEYI TAMAMLANDI")
    print("=" * 75)

    print("Mevcut final model degistirilmedi.")

    print("Tablolar:", RESULTS)

    print("Grafikler:", FIGURES)

    print(
        "Not: Bu deney kesifsel bir "
        "karsilastirmadir."
    )

    print(
        "Bagimsiz harici veri testi degildir."
    )


if __name__ == "__main__":

    main()
