
"""
ASAMA 7 - NIHAI SISTEM

2 giris, 1 cikis
5 x 3 giris kumesi
5 cikis kumesi
15 bulanik kural
Mamdani Min-Max / Centroid
"""

from pathlib import Path
from importlib import import_module
import argparse
import json
import hashlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

mf = import_module("03_membership_functions")
rg = import_module("04_rule_generation")
ms = import_module("05_mamdani_system")

ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results" / "final_15_rules"
FIGURES = ROOT / "figures" / "final_15_rules"
EVALUATION = ROOT / "results" / "evaluation"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.size"] = 11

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

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def save_csv(data, name, index=False):

    data.to_csv(
        RESULTS / name,
        index=index,
        encoding="utf-8-sig"
    )


def save_figure(fig, name):

    fig.tight_layout()

    fig.savefig(
        FIGURES / name,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 2. NIHAI MODELI OLUSTUR
# ==========================================

def build_final_model():

    with open(
        EVALUATION / "48_recommended_models.json",
        encoding="utf-8"
    ) as f:

        recommendations = json.load(f)

    candidate = recommendations["Best_Double"]

    assert candidate["Architecture"] == "Double_5x3"
    assert candidate["Rule_Count"] == 15
    assert candidate["Output_Count"] == 5
    assert candidate["Use_Other"]

    df = rg.load_data()

    model = rg.generate_rules(
        df,
        candidate
    )

    assert len(df) == 402

    assert model["Rule_Matrix"].shape == (5, 3)

    return df, model


# ==========================================
# 3. MODEL KAYDETME VE YUKLEME
# ==========================================

def save_model(model, df):

    config = {

        "Model_ID":
            model["Candidate"]["Model_ID"],

        "Candidate":
            model["Candidate"],

        "Method": "Mamdani",

        "AND": "Minimum",

        "Implication": "Minimum",

        "Aggregation": "Maximum",

        "Defuzzification": "Centroid",

        "Training_Samples": len(df),

        "Input_Variables": [
            "x4",
            "Other_Traffic"
        ],

        "Output_Variable": "y4",

        "Own_Centers":
            model["Own_Centers"].tolist(),

        "Other_Centers":
            model["Other_Centers"].tolist(),

        "Own_Labels":
            model["Own_Labels"],

        "Other_Labels":
            model["Other_Labels"],

        "Output_Parameters":
            model["Output_Design"][
                "Parameters"
            ].tolist(),

        "Output_Labels":
            model["Output_Design"]["Labels"],

        "Output_Universe": [3, 30],

        "Output_Grid_Step": 0.02,

        "Rule_Matrix":
            model["Rule_Matrix"].tolist(),

        "Dataset_SHA256":
            hashlib.sha256(
                (
                    ROOT / "data"
                    / "VehicleArrivals.csv"
                ).read_bytes()
            ).hexdigest(),

        "Evaluation_Method":
            "Nested Group Cross-Validation",

        "Selection_Constraint":
            "Two input variables",

        "External_Test": False
    }

    with open(
        RESULTS / "49_final_model.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            config,
            f,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    return config


def load_final_model():

    with open(
        RESULTS / "49_final_model.json",
        encoding="utf-8"
    ) as f:

        config = json.load(f)

    params = np.asarray(
        config["Output_Parameters"],
        dtype=float
    )

    memberships = np.column_stack([

        mf.triangle(
            mf.OUTPUT_GRID,
            *p
        )

        for p in params
    ])

    return {

        "Candidate":
            config["Candidate"],

        "Own_Centers":
            np.asarray(
                config["Own_Centers"]
            ),

        "Other_Centers":
            np.asarray(
                config["Other_Centers"]
            ),

        "Own_Labels":
            config["Own_Labels"],

        "Other_Labels":
            config["Other_Labels"],

        "Rule_Matrix":
            np.asarray(
                config["Rule_Matrix"],
                dtype=int
            ),

        "Output_Design": {

            "Parameters": params,

            "Centers": params[:, 1],

            "Labels":
                config["Output_Labels"],

            "Memberships": memberships
        }
    }


# ==========================================
# 4. UYELIK FONKSIYONLARI
# ==========================================

def membership_analysis(model):

    records = []

    inputs = [

        (
            "x4",
            model["Own_Centers"],
            model["Own_Labels"],
            "Ilgili Seridin Arac Sayisi",
            "01_own_memberships.png"
        ),

        (
            "Other_Traffic",
            model["Other_Centers"],
            model["Other_Labels"],
            "Diger Seritlerin Arac Sayisi",
            "02_other_memberships.png"
        )
    ]

    for variable, centers, labels, title, name in inputs:

        grid = np.linspace(
            centers[0],
            centers[-1],
            2001
        )

        memberships = mf.input_memberships(
            grid, centers
        )

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        for i, center in enumerate(centers):

            left = (
                centers[i - 1]
                if i > 0 else center
            )

            right = (
                centers[i + 1]
                if i < len(centers) - 1
                else center
            )

            records.append({

                "Variable": variable,

                "Label": labels[i],

                "Type": (
                    "Left_Shoulder"
                    if i == 0 else
                    "Right_Shoulder"
                    if i == len(centers) - 1
                    else "Triangle"
                ),

                "Left": left,

                "Center": center,

                "Right": right
            })

            ax.plot(
                grid,
                memberships[:, i],
                color=COLORS[i],
                linewidth=2.4,
                label=labels[i]
            )

        ax.set_title(title)
        ax.set_xlabel("Arac sayisi (arac/saat)")
        ax.set_ylabel("Uyelik derecesi")
        ax.set_xticks(centers)
        ax.set_ylim(0, 1.08)
        ax.legend()
        ax.grid(alpha=0.2)

        save_figure(fig, name)

    # Cikis uyelik fonksiyonlari

    output = model["Output_Design"]

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    for i, params in enumerate(
        output["Parameters"]
    ):

        records.append({

            "Variable": "y4",

            "Label": output["Labels"][i],

            "Type": "Triangle",

            "Left": params[0],

            "Center": params[1],

            "Right": params[2]
        })

        ax.plot(
            mf.OUTPUT_GRID,
            output["Memberships"][:, i],
            linewidth=2.4,
            color=COLORS[i],
            label=output["Labels"][i]
        )

    ax.set_title(
        "Yesil Isik Suresi Uyelik Fonksiyonlari"
    )

    ax.set_xlabel("Yesil isik suresi (s)")
    ax.set_ylabel("Uyelik derecesi")
    ax.set_xticks(output["Centers"])
    ax.set_ylim(0, 1.08)
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        "03_output_memberships.png"
    )

    table = pd.DataFrame(records)

    assert len(table) == 13

    save_csv(
        table,
        "50_membership_parameters.csv"
    )

    section("NIHAI UYELIK FONKSIYONLARI")

    print(table.to_string(index=False))

    return table


# ==========================================
# 5. NIHAI 15 KURAL
# ==========================================

def rule_analysis(model):

    rules = model["Rules"].copy()

    save_csv(
        rules,
        "51_final_rules.csv"
    )

    table = rg.rule_table(model)

    save_csv(
        table,
        "52_rule_matrix.csv",
        index=True
    )

    section("NIHAI KURAL DESTEK ANALIZI")

    columns = [

        "Rule_ID",

        "Input1_Set",

        "Input2_Set",

        "Output_Set",

        "Weighted_Output",

        "Active_Samples",

        "Effective_Samples",

        "Total_Support",

        "Support_Status",

        "Rule_Source"
    ]

    print(
        rules[columns]
        .round(5)
        .to_string(index=False)
    )

    section("NIHAI IF-THEN KURALLARI")

    for rule in rules.itertuples():

        print(

            f"K{rule.Rule_ID}: "

            f"IF x4 IS {rule.Input1_Set} "

            f"AND Other IS {rule.Input2_Set} "

            f"THEN y4 IS {rule.Output_Set}"
        )

    print("\nKURAL MATRISI")

    print(table.to_string())

    # Kural tablosunun gorsellestirilmesi

    matrix = model["Rule_Matrix"]

    output_labels = model[
        "Output_Design"
    ]["Labels"]

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    from matplotlib.colors import ListedColormap

    image = ax.imshow(
        matrix,
        cmap=ListedColormap(COLORS),
        vmin=-0.5,
        vmax=4.5,
        aspect="auto"
    )

    for i in range(5):

        for j in range(3):

            rule_id = i * 3 + j + 1

            ax.text(
                j,
                i,
                f"K{rule_id}\n"
                f"{output_labels[matrix[i, j]]}",
                ha="center",
                va="center",
                color="white",
                fontweight="bold"
            )

    ax.set_xticks(
        range(3),
        model["Other_Labels"]
    )

    ax.set_yticks(
        range(5),
        model["Own_Labels"]
    )

    ax.set_xlabel("Diger seritlerin trafigi")
    ax.set_ylabel("Ilgili seridin trafigi")
    ax.set_title("15 Kuralli Mamdani Kural Matrisi")

    colorbar = fig.colorbar(
        image,
        ax=ax,
        ticks=range(5)
    )

    colorbar.set_ticklabels(output_labels)

    save_figure(
        fig,
        "04_rule_matrix.png"
    )

    # Cikis kumelerinin kullanim analizi

    usage = pd.DataFrame({

        "Output_Set": output_labels,

        "Rule_Count": [

            int((matrix == k).sum())

            for k in range(len(output_labels))
        ]
    })

    save_csv(
        usage,
        "53_output_set_usage.csv"
    )

    section("CIKIS KUMELERININ KULLANIMI")

    print(usage.to_string(index=False))

    print("\nKural destek durumlari:")

    print(
        rules["Support_Status"]
        .value_counts()
        .to_string()
    )

    return rules


# ==========================================
# 6. AYRINTILI MAMDANI HESABI
# ==========================================

def example_calculation(model, own=230, other=500):

    detail = ms.predict_one(
        model,
        own,
        other,
        details=True
    )

    section("AYRINTILI MAMDANI HESABI")

    print("Giris 1 - x4:", own)
    print("Giris 2 - Other:", other)

    membership_records = []

    for variable, labels, values in [

        (
            "x4",
            model["Own_Labels"],
            detail["Own_Memberships"]
        ),

        (
            "Other",
            model["Other_Labels"],
            detail["Other_Memberships"]
        )
    ]:

        print("\n", variable)

        for label, value in zip(labels, values):

            print(f"{label}: {value:.6f}")

            membership_records.append({

                "Variable": variable,

                "Set": label,

                "Membership": value
            })

    save_csv(

        pd.DataFrame(membership_records),

        "54_example_fuzzification.csv"
    )

    active = pd.DataFrame([

        {

            key: value

            for key, value in rule.items()

            if key != "Clipped_Membership"
        }

        for rule in detail["Active_Rules"]
    ])

    print("\nAKTIF KURALLAR")

    print(
        active.round(6)
        .to_string(index=False)
    )

    save_csv(
        active,
        "55_example_active_rules.csv"
    )

    reference = ms.reference_prediction(
        model,
        own,
        other
    )

    assert abs(
        reference - detail["Prediction"]
    ) < 1e-3

    result = pd.DataFrame([{

        "Own_Traffic": own,

        "Other_Traffic": other,

        "Area": detail["Area"],

        "Moment": detail["Moment"],

        "Centroid": detail["Prediction"],

        "Scikit_Fuzzy_Centroid": reference,

        "Absolute_Difference":
            abs(reference - detail["Prediction"])
    }])

    save_csv(
        result,
        "56_example_centroid.csv"
    )

    save_csv(

        pd.DataFrame({

            "Output_Value": mf.OUTPUT_GRID,

            "Aggregated_Membership":
                detail["Aggregated"]
        }),

        "57_aggregated_output.csv"
    )

    print("\nBirlesik alan:", detail["Area"])
    print("Birinci moment:", detail["Moment"])
    print("Centroid:", detail["Prediction"])
    print("Scikit-fuzzy:", reference)

    # Her aktif kuralin kirpilmis cikisi

    active_rules = detail["Active_Rules"]

    fig, axes = plt.subplots(
        len(active_rules),
        1,
        figsize=(10, 3 * len(active_rules)),
        squeeze=False
    )

    for ax, rule in zip(
        axes.ravel(),
        active_rules
    ):

        index = rule["Output_Index"]

        original = model[
            "Output_Design"
        ]["Memberships"][:, index]

        clipped = rule[
            "Clipped_Membership"
        ]

        alpha = rule["Firing_Strength"]

        ax.plot(
            mf.OUTPUT_GRID,
            original,
            color=COLORS[index],
            linestyle="--"
        )

        ax.fill_between(
            mf.OUTPUT_GRID,
            clipped,
            color=COLORS[index],
            alpha=0.35
        )

        ax.axhline(
            alpha,
            color="gray",
            linestyle=":"
        )

        ax.set_title(

            f"K{rule['Rule_ID']} - "

            f"{rule['Output_Set']} - "

            f"MIN={alpha:.4f}"
        )

        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Uyelik")
        ax.grid(alpha=0.2)

    axes[-1, 0].set_xlabel("Sure (s)")

    save_figure(
        fig,
        "05_individual_rule_outputs.png"
    )

    # Birlesik bulanik alan

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    output = model["Output_Design"]

    for i, label in enumerate(output["Labels"]):

        ax.plot(
            mf.OUTPUT_GRID,
            output["Memberships"][:, i],
            linestyle="--",
            color=COLORS[i],
            alpha=0.65,
            label=label
        )

    ax.fill_between(

        mf.OUTPUT_GRID,

        detail["Aggregated"],

        color="#3268A2",

        alpha=0.35,

        label="MAX birlestirme"
    )

    ax.axvline(

        detail["Prediction"],

        color="red",

        linewidth=2,

        linestyle="--",

        label=(
            f"Centroid = "
            f"{detail['Prediction']:.4f} s"
        )
    )

    ax.set_title(

        f"Mamdani Durulastirma: "
        f"x4={own}, Other={other}"
    )

    ax.set_xlabel("Yesil isik suresi (s)")
    ax.set_ylabel("Uyelik derecesi")
    ax.set_ylim(0, 1.08)
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        "06_centroid_defuzzification.png"
    )


# ==========================================
# 7. KONTROL YUZEYI VE KONTUR GRAFIGI
# ==========================================

def surface_analysis(model):

    X, Y, Z, audit = ms.control_surface(
        model,
        grid_size=101
    )

    save_csv(

        pd.DataFrame([audit]),

        "58_surface_audit.csv"
    )

    save_csv(

        pd.DataFrame({

            "Own_Traffic": X.ravel(),

            "Other_Traffic": Y.ravel(),

            "Predicted": Z.ravel()
        }),

        "59_control_surface.csv"
    )

    # 3 boyutlu kontrol yuzeyi

    fig = plt.figure(
        figsize=(11, 8)
    )

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    surface = ax.plot_surface(

        X, Y, Z,

        cmap="viridis",

        edgecolor="none"
    )

    ax.set_xlabel("x4 (arac/saat)")
    ax.set_ylabel("Other (arac/saat)")
    ax.set_zlabel("Yesil sure (s)")

    ax.set_title(
        "15 Kuralli Mamdani Kontrol Yuzeyi"
    )

    fig.colorbar(
        surface,
        ax=ax,
        shrink=0.65,
        label="Yesil sure (s)"
    )

    save_figure(
        fig,
        "07_control_surface_3d.png"
    )

    # 2 boyutlu kontur

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    contour = ax.contourf(
    X, Y, Z,
    levels=np.linspace(8, 25, 35),
    cmap="viridis"
    )

    # Sayisal yuvarlama farklarini gorselde gider
    Z_plot = np.round(Z, decimals=10)

    contour = ax.contourf(
    X,
    Y,
    Z_plot,
    levels=np.linspace(
        Z_plot.min(),
        Z_plot.max(),
        31
    ),
    cmap="viridis",
    extend="both"
    )

    fig.colorbar(
        contour,
        ax=ax,
        label="Yesil sure (s)"
    )

    ax.set_xlabel("x4 (arac/saat)")
    ax.set_ylabel("Other (arac/saat)")
    ax.set_title("Yesil Sure Kontur Grafigi")

    save_figure(
        fig,
        "08_contour_plot.png"
    )

    # Sabit ikinci girislerde model davranisi

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    own_values = np.linspace(
        0, 360, 1001
    )

    for other in [0, 215, 430, 565, 700]:

        predictions = ms.predict_batch(

            model,

            own_values,

            np.full(
                len(own_values),
                other
            )
        )

        ax.plot(

            own_values,

            predictions,

            linewidth=2,

            label=f"Other={other}"
        )

    ax.set_xlabel("x4 (arac/saat)")
    ax.set_ylabel("Yesil sure (s)")
    ax.set_title("Sabit Other Degerlerinde Model Davranisi")
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        "09_input_effects.png"
    )

    section("KONTROL YUZEYI DENETIMI")

    for key, value in audit.items():

        print(key, ":", value)

    assert np.isfinite(Z).all()

    return audit


# ==========================================
# 8. DIS CV PERFORMANSI
# ==========================================

def evaluation_analysis(df):

    summary = pd.read_csv(

        EVALUATION
        / "40_mamdani_nested_cv_summary.csv"
    )

    selected = summary.loc[

        summary["Model"] == "Best_Double"

    ].copy()

    assert len(selected) == 1

    save_csv(
        selected,
        "60_final_cv_performance.csv"
    )

    section("IKI GIRISLI MODEL - DIS CV")

    print(

        selected.round(6)
        .to_string(index=False)
    )

    predictions = pd.read_csv(

        EVALUATION
        / "37_mamdani_oof_predictions.csv"
    )

    predictions = predictions.loc[

        predictions["Model"] == "Best_Double"

    ].sort_values("Row_Index").copy()

    assert len(predictions) == len(df)

    assert predictions["Row_Index"].is_unique

    indices = predictions[
        "Row_Index"
    ].to_numpy(dtype=int)

    assert np.array_equal(
        indices,
        np.arange(len(df))
    )

    assert np.allclose(
        predictions["Actual"],
        df.iloc[indices]["y4"]
    )

    predictions["Error"] = (

        predictions["Actual"]

        - predictions["Predicted"]
    )

    predictions["Absolute_Error"] = (
        predictions["Error"].abs()
    )

    predictions["Own_Traffic"] = (
        df.iloc[indices]["x4"].to_numpy()
    )

    predictions["Other_Traffic"] = (
        df.iloc[indices]["Other_Traffic"]
        .to_numpy()
    )

    save_csv(
        predictions,
        "61_final_oof_predictions.csv"
    )

    thresholds = pd.DataFrame([

        {

            "Threshold": t,

            "Samples": int(
                (
                    predictions["Absolute_Error"]
                    <= t
                ).sum()
            ),

            "Percentage": 100 * (
                predictions["Absolute_Error"]
                <= t
            ).mean()
        }

        for t in [0.5, 1, 2, 3]
    ])

    save_csv(
        thresholds,
        "62_error_thresholds.csv"
    )

    section("HATA ESIKLERI")

    print(
        thresholds.round(6)
        .to_string(index=False)
    )

    section("EN YUKSEK 5 DIS CV HATASI")

    print(

        predictions.nlargest(
            5,
            "Absolute_Error"
        ).round(6).to_string(index=False)
    )

    # Referans ve tahmin

    fig, ax = plt.subplots(
        figsize=(7, 7)
    )

    ax.scatter(

        predictions["Actual"],

        predictions["Predicted"],

        color="#3268A2",

        alpha=0.5
    )

    ax.plot(
        [8, 25],
        [8, 25],
        "k--",
        label="Ideal tahmin"
    )

    ax.set_xlim(7, 26)
    ax.set_ylim(7, 26)
    ax.set_aspect("equal")
    ax.set_xlabel("Referans sure (s)")
    ax.set_ylabel("Tahmini sure (s)")
    ax.set_title("15 Kuralli Model - Dis CV")
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        "10_actual_vs_predicted.png"
    )

    # Hata dagilimi

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.hist(

        predictions["Error"],

        bins=25,

        color="#3268A2",

        edgecolor="white"
    )

    ax.axvline(
        0,
        color="black",
        linestyle="--"
    )

    ax.set_xlabel("Referans - Tahmin (s)")
    ax.set_ylabel("Ornek sayisi")
    ax.set_title("Dis CV Hata Dagilimi")

    save_figure(
        fig,
        "11_error_distribution.png"
    )

    return selected


# ==========================================
# 9. KURAL MERKEZI TESTLERI
# ==========================================

def verify_model(model, df):

    section("MATEMATIKSEL DOGRULAMA")

    records = []

    matrix = model["Rule_Matrix"]

    for i, own in enumerate(
        model["Own_Centers"]
    ):

        for j, other in enumerate(
            model["Other_Centers"]
        ):

            expected = model[
                "Output_Design"
            ]["Centers"][matrix[i, j]]

            predicted = ms.predict_one(
                model,
                own,
                other
            )

            passed = np.isclose(
                predicted,
                expected,
                atol=1e-6
            )

            assert passed

            records.append({

                "Rule_ID": i * 3 + j + 1,

                "Own_Traffic": own,

                "Other_Traffic": other,

                "Expected": expected,

                "Predicted": predicted,

                "Passed": passed
            })

    save_csv(

        pd.DataFrame(records),

        "63_rule_center_tests.csv"
    )

    print("Kural merkezi testleri: 15/15")

    # JSON kayit-yukleme testi

    loaded = load_final_model()

    original_predictions = (
        ms.predict_dataframe(model, df)
    )

    loaded_predictions = (
        ms.predict_dataframe(loaded, df)
    )

    assert np.allclose(

        original_predictions,

        loaded_predictions,

        atol=1e-10,

        rtol=0
    )

    print("JSON kayit-yukleme: BASARILI")

    # Kutuphane referans testi

    rng = np.random.default_rng(42)

    differences = []

    for own, other in zip(

        rng.uniform(0, 360, 30),

        rng.uniform(0, 700, 30)
    ):

        predicted = ms.predict_one(
            model,
            own,
            other
        )

        reference = ms.reference_prediction(
            model,
            own,
            other
        )

        differences.append(
            abs(predicted - reference)
        )

    assert max(differences) < 1e-3

    print("Scikit-fuzzy testi: BASARILI")

    print(
        "Maksimum hesaplama farki:",
        max(differences)
    )


# ==========================================
# 10. ANA PROGRAM
# ==========================================

def main():

    df, model = build_final_model()

    section("NIHAI MAMDANI SISTEMI")

    print(
        "Model:",
        model["Candidate"]["Model_ID"]
    )

    print("Veri sayisi:", len(df))
    print("Giris sayisi: 2")
    print("Cikis sayisi: 1")
    print("Giris kumeleri: 5 x 3")
    print("Cikis kumeleri: 5")
    print("Toplam uyelik fonksiyonu: 13")
    print("Kural sayisi: 15")

    save_model(model, df)

    membership_analysis(model)

    rules = rule_analysis(model)

    verify_model(model, df)

    example_calculation(
        model,
        own=230,
        other=500
    )

    audit = surface_analysis(model)

    evaluation_analysis(df)

    section("NIHAI SISTEM OZETI")

    print(
        "Yeterli destekli kural:",

        (
            rules["Support_Status"]
            == "Data_Supported"
        ).sum()
    )

    print(
        "Zayif destekli kural:",

        (
            rules["Support_Status"]
            == "Weak_Support"
        ).sum()
    )

    print(
        "Desteksiz kural:",

        (
            rules["Support_Status"]
            == "Unsupported"
        ).sum()
    )

    print(
        "Kural matrisi denetimi:",

        model["Audit"]
    )

    print(
        "Kontrol yuzeyinde bos tahmin:",

        audit["NaN_Count"]
    )

    print("Model kaydedildi.")

    print("\nTablolar:", RESULTS)

    print("Grafikler:", FIGURES)

    print(
        "\nNot: Iki girisli mimari "
        "ders projesi tercihi olarak secilmistir."
    )

    print(
        "Tek girisli modelin dis CV performansi "
        "daha yuksektir."
    )

    print(
        "Raporlanan performans onceki "
        "Best_Double dis CV tahminlerine aittir."
    )

    print(
        "Bagimsiz harici veri testi yoktur."
    )

    section("ASAMA 7 TAMAMLANDI")


# ==========================================
# 11. TERMINALDEN TAHMIN
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--predict",
        nargs=2,
        type=float,
        metavar=("OWN", "OTHER")
    )

    args = parser.parse_args()

    if args.predict is None:

        main()

    else:

        own, other = args.predict

        if not np.isfinite([own, other]).all():

            parser.error(
                "Girisler sonlu olmali."
            )

        if not 0 <= own <= 360:

            parser.error(
                "x4, 0-360 arasinda olmali."
            )

        if not 0 <= other <= 700:

            parser.error(
                "Other, 0-700 arasinda olmali."
            )

        model = load_final_model()

        detail = ms.predict_one(

            model,

            own,

            other,

            details=True
        )

        print(f"x4: {own}")
        print(f"Other: {other}")

        print(

            f"Tahmini yesil sure: "

            f"{detail['Prediction']:.4f} saniye"
        )

        print("\nAktif kurallar:")

        for rule in detail["Active_Rules"]:

            print(

                f"K{rule['Rule_ID']}: "

                f"{rule['Output_Set']} | "

                f"MIN={rule['Firing_Strength']:.4f}"
            )
