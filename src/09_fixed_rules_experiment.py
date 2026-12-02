
"""
ASAMA 9
Sabit Kural Tabani ile Cikis Uyelik Fonksiyonu Deneyi

A: Orijinal - 5 ucgen
B: 4 ucgen + sag omuz
C: Sol omuz + 3 ucgen + sag omuz
D: C modeli + 8-25 saniye cikis sinirlandirmasi

Her dis katta kurallar yalnizca egitim
verisinden olusturulur.

Dort modelde ayni kural matrisi kullanilir.
Mevcut final model degistirilmez.
"""

from pathlib import Path
from importlib import import_module
from copy import deepcopy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

exp = import_module(
    "08_output_membership_experiment"
)

rg = import_module("04_rule_generation")

ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results" / "final_output_experiment"
FIGURES = ROOT / "figures" / "final_output_experiment"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

GRID = exp.GRID

OUTPUT_MIN = 8.0
OUTPUT_MAX = 25.0

DESIGNS = [
    "A_Original",
    "B_RightShoulder",
    "C_BothShoulders",
    "D_BothShoulders_Clipped"
]

COLORS = [
    "#3268A2",
    "#29976D",
    "#D97736",
    "#8656AC",
    "#CB5264"
]


# ==========================================
# 1. YARDIMCI FONKSIYONLAR
# ==========================================

def section(title):

    print("\n" + "=" * 85)
    print(title)
    print("=" * 85)


def save_csv(data, name):

    data.to_csv(
        RESULTS / name,
        index=False,
        encoding="utf-8-sig"
    )


def save_figure(fig, name):

    fig.tight_layout()

    fig.savefig(
        FIGURES / name,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 2. CIKIS UYELIK FONKSIYONLARI
# ==========================================

def calculate_centers(memberships):

    centers = []

    for k in range(memberships.shape[1]):

        membership = memberships[:, k]

        area = np.trapezoid(
            membership,
            GRID
        )

        assert area > 0

        moment = np.trapezoid(
            GRID * membership,
            GRID
        )

        centers.append(moment / area)

    return np.asarray(centers)


def build_models(train):

    # Orijinal kurallar egitimden
    # yalnizca bir kez olusturulur.

    original = exp.build_model(
        train,
        "A_Original"
    )

    original["Candidate"]["Model_ID"] = (
        "A_Original"
    )

    original["Output_Types"] = [
        "Triangle"
    ] * 5

    original["Clipping"] = False

    # --------------------------------------
    # MODEL B: SAG OMUZ
    # --------------------------------------

    right = deepcopy(original)

    right["Candidate"]["Model_ID"] = (
        "B_RightShoulder"
    )

    right["Output_Design"] = (
        exp.create_output(
            "C_RightShoulder"
        )
    )

    right["Output_Types"] = [
        "Triangle",
        "Triangle",
        "Triangle",
        "Triangle",
        "Right_Shoulder"
    ]

    right["Clipping"] = False

    # --------------------------------------
    # MODEL C: IKI UCTA OMUZ
    # --------------------------------------

    both = deepcopy(right)

    both["Candidate"]["Model_ID"] = (
        "C_BothShoulders"
    )

    output = both["Output_Design"]

    memberships = output[
        "Memberships"
    ].copy()

    # Sol omuz:
    # y <= 8       -> uyelik = 1
    # 8 < y < 13   -> dogrusal azalma
    # y >= 13      -> uyelik = 0

    memberships[:, 0] = np.clip(

        (13.0 - GRID) / 5.0,

        0.0,

        1.0
    )

    output["Memberships"] = memberships

    # Bunlar yeni fonksiyonlarin tam
    # ateslemedeki agirlik merkezleridir.
    # Kurallari yeniden atamak icin
    # KULLANILMAZ.

    output["Centers"] = calculate_centers(
        memberships
    )

    both["Output_Types"] = [
        "Left_Shoulder",
        "Triangle",
        "Triangle",
        "Triangle",
        "Right_Shoulder"
    ]

    both["Clipping"] = False

    # --------------------------------------
    # MODEL D: SINIRLANDIRILMIS C
    # --------------------------------------

    clipped = deepcopy(both)

    clipped["Candidate"]["Model_ID"] = (
        "D_BothShoulders_Clipped"
    )

    clipped["Clipping"] = True

    models = {

        DESIGNS[0]: original,

        DESIGNS[1]: right,

        DESIGNS[2]: both,

        DESIGNS[3]: clipped
    }

    # --------------------------------------
    # ORTAK KURAL TABANI DENETIMI
    # --------------------------------------

    for model in models.values():

        assert np.array_equal(

            original["Rule_Matrix"],

            model["Rule_Matrix"]
        )

        assert np.array_equal(

            original["Own_Centers"],

            model["Own_Centers"]
        )

        assert np.array_equal(

            original["Other_Centers"],

            model["Other_Centers"]
        )

        memberships = model[
            "Output_Design"
        ]["Memberships"]

        assert np.isfinite(
            memberships
        ).all()

        assert np.all(
            memberships >= 0
        )

        assert np.all(
            memberships <= 1
        )

        # Orta uc cikis fonksiyonu
        # hicbir modelde degismez.

        assert np.array_equal(

            original["Output_Design"][
                "Memberships"
            ][:, 1:4],

            memberships[:, 1:4]
        )

        # Tum giris kombinasyonlari
        # kurallarla kapsanir.

        assert model[
            "Rule_Matrix"
        ].shape == (5, 3)

    assert np.array_equal(

        both["Output_Design"][
            "Memberships"
        ],

        clipped["Output_Design"][
            "Memberships"
        ]
    )

    return models


# ==========================================
# 3. MAMDANI TAHMINI
# ==========================================

def predict(model, own, other):

    # Min-Max ve Centroid hesabini
    # mevcut deney fonksiyonundan al.

    raw = exp.predict(
        model,
        own,
        other
    )

    # Yalnizca D modelinde sinirlandirma
    # uygulanir.

    if model["Clipping"]:

        final = np.clip(

            raw,

            OUTPUT_MIN,

            OUTPUT_MAX
        )

    else:

        final = raw.copy()

    return raw, final


def predict_df(model, data):

    return predict(

        model,

        data["x4"].to_numpy(),

        data["Other_Traffic"].to_numpy()
    )


# ==========================================
# 4. MATEMATIKSEL DENETIM
# ==========================================

def verify_output_memberships(models):

    records = []

    for name, model in models.items():

        memberships = model[
            "Output_Design"
        ]["Memberships"]

        centers = calculate_centers(
            memberships
        )

        labels = model[
            "Output_Design"
        ]["Labels"]

        for i, label in enumerate(labels):

            records.append({

                "Design": name,

                "Output_Set": label,

                "Type":
                    model["Output_Types"][i],

                "Full_Activation_Centroid":
                    centers[i]
            })

    # Sol omuzun dilsel monotonlugu:
    # Sure arttikca uyelik artmamali.

    left = models[
        "C_BothShoulders"
    ]["Output_Design"]["Memberships"][:, 0]

    assert np.all(
        np.diff(left) <= 1e-10
    )

    assert np.allclose(

        left[GRID <= 8 + 1e-10],

        1.0
    )

    # Sag omuzun dilsel monotonlugu:
    # Sure arttikca uyelik azalmamali.

    right = models[
        "C_BothShoulders"
    ]["Output_Design"]["Memberships"][:, -1]

    assert np.all(
        np.diff(right) >= -1e-10
    )

    assert np.allclose(

        right[GRID >= 23 - 1e-10],

        1.0
    )

    table = pd.DataFrame(records)

    save_csv(
        table,
        "74_output_centroids.csv"
    )

    section("CIKIS FONKSIYONU DENETIMI")

    print(
        table.round(6)
        .to_string(index=False)
    )

    print("\nSol omuz monotonlugu: BASARILI")
    print("Sag omuz monotonlugu: BASARILI")
    print("Uyelik araligi 0-1: BASARILI")
    print("Ortak kural tabani: BASARILI")


# ==========================================
# 5. PERFORMANS DEGERLENDIRMESI
# ==========================================

def detailed_metrics(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    scores = exp.metrics(
        actual,
        predicted
    )

    errors = actual - predicted

    low = actual <= 9

    medium = (
        (actual >= 10)
        & (actual <= 15)
    )

    high = actual >= 16

    scores.update({

        "Low_Samples": int(low.sum()),

        "Low_MAE":
            np.abs(errors[low]).mean()
            if low.any() else np.nan,

        "Low_Bias":
            errors[low].mean()
            if low.any() else np.nan,

        "Medium_MAE":
            np.abs(errors[medium]).mean()
            if medium.any() else np.nan,

        "High_MAE":
            np.abs(errors[high]).mean()
            if high.any() else np.nan,

        "Overall_Bias":
            errors.mean(),

        "Below_8_Count":
            int((predicted < 8 - 1e-6).sum()),

        "Above_25_Count":
            int((predicted > 25 + 1e-6).sum())
    })

    return scores


def evaluate_models(df):

    splits = pd.read_csv(

        ROOT / "results"
        / "10_outer_splits.csv"
    )

    records = []
    fold_records = []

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

        assert set(train_idx).isdisjoint(
            test_idx
        )

        assert (
            set(train_idx) | set(test_idx)
            == set(range(len(df)))
        )

        train = df.iloc[train_idx]

        test = df.iloc[test_idx]

        assert set(
            train["x4"]
        ).isdisjoint(
            set(test["x4"])
        )

        models = build_models(train)

        section(f"DIS KAT {fold}")

        for name, model in models.items():

            raw, predicted = predict_df(
                model,
                test
            )

            scores = detailed_metrics(

                test["y4"],

                predicted
            )

            fold_records.append({

                "Design": name,

                "Outer_Fold": fold,

                **scores
            })

            print(

                f"{name:28s} | "

                f"RMSE={scores['RMSE']:.6f} | "

                f"MAE={scores['MAE']:.6f}"
            )

            for idx, r, p in zip(

                test_idx,

                raw,

                predicted
            ):

                records.append({

                    "Design": name,

                    "Outer_Fold": fold,

                    "Row_Index": idx,

                    "Actual": df.iloc[idx]["y4"],

                    "Raw_Centroid": r,

                    "Predicted": p,

                    "Was_Clipped":
                        abs(r - p) > 1e-6
                })

        print("Kural tabanlari ayni.")
        print("Grup cakismasi yok.")

    predictions = pd.DataFrame(records)

    summary_records = []

    for name, group in predictions.groupby(
        "Design"
    ):

        assert len(group) == len(df)

        assert group["Row_Index"].is_unique

        scores = detailed_metrics(

            group["Actual"],

            group["Predicted"]
        )

        summary_records.append({

            "Design": name,

            **scores,

            "Clipped_Samples":
                int(group["Was_Clipped"].sum())
        })

    summary = pd.DataFrame(
        summary_records
    )

    # C ve D'nin ham centroidleri
    # ayni olmalidir.

    c = predictions.loc[

        predictions["Design"]
        == "C_BothShoulders"

    ].sort_values("Row_Index")

    d = predictions.loc[

        predictions["Design"]
        == "D_BothShoulders_Clipped"

    ].sort_values("Row_Index")

    assert np.allclose(

        c["Raw_Centroid"],

        d["Raw_Centroid"],

        atol=1e-10,

        rtol=0
    )

    assert np.allclose(

        d["Predicted"],

        np.clip(

            c["Predicted"],

            OUTPUT_MIN,

            OUTPUT_MAX
        ),

        atol=1e-10,

        rtol=0
    )

    assert (
        d["Predicted"] >= OUTPUT_MIN
    ).all()

    assert (
        d["Predicted"] <= OUTPUT_MAX
    ).all()

    save_csv(
        summary,
        "75_performance_summary.csv"
    )

    save_csv(
        predictions,
        "76_oof_predictions.csv"
    )

    save_csv(

        pd.DataFrame(fold_records),

        "77_fold_performance.csv"
    )

    return summary, predictions


# ==========================================
# 6. ONCEKI SONUCLARIN DOGRULANMASI
# ==========================================

def verify_baselines(predictions):

    old = pd.read_csv(

        ROOT / "results"
        / "evaluation"
        / "37_mamdani_oof_predictions.csv"
    )

    old = old.loc[

        old["Model"] == "Best_Double"

    ].sort_values("Row_Index")

    baseline = predictions.loc[

        predictions["Design"] == "A_Original"

    ].sort_values("Row_Index")

    assert np.array_equal(

        old["Row_Index"].to_numpy(),

        baseline["Row_Index"].to_numpy()
    )

    difference = np.max(

        np.abs(

            old["Predicted"].to_numpy()

            - baseline["Predicted"].to_numpy()
        )
    )

    section("ONCEKI MODEL DOGRULAMASI")

    print(
        "A modeli maksimum fark:",
        difference
    )

    assert difference < 1e-6

    print("Orijinal model: BASARILI")

    # B modelinin onceki deneydeki
    # RMSE degerini de kontrol et.

    b = predictions.loc[

        predictions["Design"]
        == "B_RightShoulder"
    ]

    b_rmse = np.sqrt(

        np.mean(

            (b["Actual"] - b["Predicted"]) ** 2
        )
    )

    assert np.isclose(

        b_rmse,

        0.771749,

        atol=2e-6,

        rtol=0
    )

    print(
        "Onceki sag omuz RMSE:",
        b_rmse
    )

    print("Sag omuz modeli: BASARILI")


# ==========================================
# 7. KONTROL YUZEYI DENETIMI
# ==========================================

def surface_analysis(models):

    original = models["A_Original"]

    x = np.unique(np.r_[

        np.linspace(0, 360, 101),

        original["Own_Centers"]
    ])

    o = np.unique(np.r_[

        np.linspace(0, 700, 101),

        original["Other_Centers"]
    ])

    X, Y = np.meshgrid(x, o)

    audits = []
    surfaces = {}

    for name, model in models.items():

        raw, predicted = predict(

            model,

            X.ravel(),

            Y.ravel()
        )

        Z = predicted.reshape(X.shape)

        surfaces[name] = Z

        dx = np.diff(Z, axis=1)

        dy = np.diff(Z, axis=0)

        assert np.isfinite(Z).all()

        audits.append({

            "Design": name,

            "Grid_Points": Z.size,

            "NaN_Count":
                int(np.isnan(Z).sum()),

            "Raw_Minimum": raw.min(),

            "Raw_Maximum": raw.max(),

            "Minimum": Z.min(),

            "Maximum": Z.max(),

            "Below_8_Count":
                int((Z < 8 - 1e-6).sum()),

            "Above_25_Count":
                int((Z > 25 + 1e-6).sum()),

            "Clipped_Grid_Points":
                int(
                    (
                        np.abs(raw - predicted)
                        > 1e-6
                    ).sum()
                ),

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
                ).size
        })

    audit_df = pd.DataFrame(audits)

    save_csv(

        audit_df,

        "78_surface_audit.csv"
    )

    # Ayni renk ve eksen araligi ile
    # kontrol yuzeylerini karsilastir.

    lower = min(
        Z.min()
        for Z in surfaces.values()
    )

    upper = max(
        Z.max()
        for Z in surfaces.values()
    )

    for name, Z in surfaces.items():

        fig = plt.figure(
            figsize=(10, 8)
        )

        ax = fig.add_subplot(
            111,
            projection="3d"
        )

        surface = ax.plot_surface(

            X, Y, Z,

            cmap="viridis",

            vmin=lower,

            vmax=upper,

            edgecolor="none"
        )

        ax.set_xlabel("x4 (arac/saat)")
        ax.set_ylabel("Other (arac/saat)")
        ax.set_zlabel("Yesil sure (s)")
        ax.set_zlim(lower, upper)
        ax.set_title(name)

        fig.colorbar(
            surface,
            ax=ax,
            shrink=0.6
        )

        save_figure(

            fig,

            f"surface_{name}.png"
        )

        # Kontur grafikleri

        fig, ax = plt.subplots(
            figsize=(10, 7)
        )

        contour = ax.contourf(

            X, Y,

            np.round(Z, 10),

            levels=np.linspace(
                lower,
                upper,
                40
            ),

            cmap="viridis",

            extend="both"
        )

        ax.set_xlabel("x4 (arac/saat)")
        ax.set_ylabel("Other (arac/saat)")
        ax.set_title(name)

        fig.colorbar(
            contour,
            ax=ax,
            label="Yesil sure (s)"
        )

        save_figure(

            fig,

            f"contour_{name}.png"
        )

    return audit_df


# ==========================================
# 8. UYELIK FONKSIYONU GRAFIKLERI
# ==========================================

def plot_memberships(models):

    # C ve D'nin uyelik fonksiyonlari
    # ayni oldugu icin tek grafik yeterli.

    for name in DESIGNS[:3]:

        model = models[name]

        output = model["Output_Design"]

        fig, ax = plt.subplots(
            figsize=(11, 5)
        )

        for i, label in enumerate(
            output["Labels"]
        ):

            ax.plot(

                GRID,

                output["Memberships"][:, i],

                color=COLORS[i],

                linewidth=2.5,

                label=label
            )

        ax.axvline(
            8,
            color="gray",
            linestyle=":"
        )

        ax.axvline(
            25,
            color="gray",
            linestyle=":"
        )

        ax.set_xticks(
            [3, 8, 11, 14, 18, 23, 25, 30]
        )

        ax.set_xlim(GRID.min(), GRID.max())
        ax.set_ylim(0, 1.08)
        ax.set_xlabel("Yesil isik suresi (s)")
        ax.set_ylabel("Uyelik derecesi")
        ax.set_title(name)
        ax.legend()
        ax.grid(alpha=0.2)

        save_figure(

            fig,

            f"membership_{name}.png"
        )


# ==========================================
# 9. ORNEK TRAFIK SENARYOLARI
# ==========================================

def scenario_analysis(models):

    scenarios = [

        (0, 0),

        (50, 100),

        (100, 200),

        (150, 430),

        (180, 400),

        (200, 430),

        (230, 500),

        (260, 700),

        (300, 658),

        (351, 666),

        (360, 700)
    ]

    records = []

    for own, other in scenarios:

        row = {
            "x4": own,
            "Other": other
        }

        for name, model in models.items():

            raw, final = predict(

                model,

                [own],

                [other]
            )

            row[name] = final[0]

            if name == "D_BothShoulders_Clipped":

                row["D_Raw_Centroid"] = raw[0]

        records.append(row)

    table = pd.DataFrame(records)

    save_csv(

        table,

        "79_scenario_predictions.csv"
    )

    return table


# ==========================================
# 10. PERFORMANS GRAFIKLERI
# ==========================================

def plot_performance(summary):

    data = summary.set_index(
        "Design"
    )

    for metric, name in [

        ("RMSE", "01_rmse_comparison.png"),

        ("Low_MAE", "02_low_duration_mae.png"),

        ("High_MAE", "03_high_duration_mae.png")
    ]:

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        bars = ax.bar(

            ["A", "B", "C", "D"],

            data[metric].to_numpy(),

            color=[
                "#3268A2",
                "#29976D",
                "#D97736",
                "#8656AC"
            ]
        )

        ax.bar_label(
            bars,
            fmt="%.4f",
            padding=3
        )

        ax.set_xlabel("Cikis tasarimi")
        ax.set_ylabel("Hata (s)")
        ax.set_title(metric + " Karsilastirmasi")
        ax.margins(y=0.15)
        ax.grid(axis="y", alpha=0.2)

        save_figure(fig, name)


# ==========================================
# 11. ANA PROGRAM
# ==========================================

def main():

    df = rg.load_data()

    assert len(df) == 402

    assert df["y4"].between(
        OUTPUT_MIN,
        OUTPUT_MAX
    ).all()

    section("NIHAI CIKIS TASARIMI DENEYI")

    print("Veri sayisi:", len(df))
    print("Model sayisi: 4")
    print("Giris sayisi: 2")
    print("Cikis sayisi: 1")
    print("Kural sayisi: 15")
    print("Dis kat sayisi: 5")

    # Dis kat performansi

    summary, predictions = evaluate_models(
        df
    )

    verify_baselines(predictions)

    # Tum veri ile yapisal denetim

    models = build_models(df)

    verify_output_memberships(models)

    plot_memberships(models)

    surface = surface_analysis(models)

    scenarios = scenario_analysis(models)

    plot_performance(summary)

    # --------------------------------------
    # SONUC TABLOLARI
    # --------------------------------------

    section("GENEL DIS CV PERFORMANSI")

    columns = [

        "Design",
        "Samples",
        "R2",
        "MAE",
        "RMSE",
        "Within_1s_Percent",
        "Max_Error",
        "Clipped_Samples"
    ]

    print(

        summary[columns]
        .round(6)
        .to_string(index=False)
    )

    section("SURE GRUPLARINA GORE HATALAR")

    columns = [

        "Design",
        "Low_MAE",
        "Low_Bias",
        "Medium_MAE",
        "High_MAE",
        "High_Bias",
        "Overall_Bias"
    ]

    print(

        summary[columns]
        .round(6)
        .to_string(index=False)
    )

    section("KONTROL YUZEYI VE CIKIS ARALIGI")

    columns = [

        "Design",
        "Grid_Points",
        "NaN_Count",
        "Raw_Minimum",
        "Raw_Maximum",
        "Minimum",
        "Maximum",
        "Below_8_Count",
        "Above_25_Count",
        "Clipped_Grid_Points",
        "Used_Output_Sets"
    ]

    print(

        surface[columns]
        .round(6)
        .to_string(index=False)
    )

    section("MONOTONLUK DENETIMI")

    columns = [

        "Design",
        "Own_Decreasing_Percent",
        "Other_Decreasing_Percent",
        "Own_Max_Decrease",
        "Other_Max_Decrease"
    ]

    print(

        surface[columns]
        .round(6)
        .to_string(index=False)
    )

    section("ORNEK TRAFIK SENARYOLARI")

    print(

        scenarios.round(6)
        .to_string(index=False)
    )

    section("ORTAK 15 KURALLI MATRİS")

    print(

        rg.rule_table(
            models["A_Original"]
        ).to_string()
    )

    section("RMSE SIRALAMASI")

    print(

        summary[

            ["Design", "R2", "MAE", "RMSE"]

        ].sort_values("RMSE")

        .round(6)

        .to_string(index=False)
    )

    section("DENEY TAMAMLANDI")

    print("Ortak kural tabani: BASARILI")

    print("Sol omuz kontrolu: BASARILI")

    print("Sag omuz kontrolu: BASARILI")

    print("D modeli cikis siniri: BASARILI")

    print("Mevcut final model degistirilmedi.")

    print("\nTablolar:", RESULTS)

    print("Grafikler:", FIGURES)

    print(

        "\nNot: 8-25 saniye veri setine "

        "dayali uygulama siniridir."
    )

    print(

        "Gercek kavsagin fiziksel "

        "sinirlari oldugu dogrulanmamistir."
    )

    print(

        "Deney kesifseldir. "

        "Bagimsiz harici test degildir."
    )


if __name__ == "__main__":

    main()
