
"""
ASAMA 6
Mamdani Model Secimi ve Degerlendirme

- 36 aday model
- 5 dis kat
- 3 ic kat
- Veri tabanli kural olusturma
- Tek ve iki girisli model karsilastirmasi
- Random Forest referans karsilastirmasi
- Kural destegi ve kontrol yuzeyi denetimi
"""

from pathlib import Path
from importlib import import_module
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

mf = import_module("03_membership_functions")
rg = import_module("04_rule_generation")
ms = import_module("05_mamdani_system")

ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results" / "evaluation"
FIGURES = ROOT / "figures" / "evaluation"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams["savefig.dpi"] = 300

RMSE_TOLERANCE = 0.05


# ==========================================
# 1. YARDIMCI FONKSIYONLAR
# ==========================================

def section(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def save_table(data, name):

    data.to_csv(
        RESULTS / name,
        index=False,
        encoding="utf-8-sig"
    )


def save_figure(fig, name):

    fig.tight_layout()

    fig.savefig(
        FIGURES / name,
        bbox_inches="tight"
    )

    plt.close(fig)


def metrics(actual, predicted):

    mse = mean_squared_error(
        actual,
        predicted
    )

    return {
        "R2": r2_score(actual, predicted),
        "MAE": mean_absolute_error(
            actual, predicted
        ),
        "MSE": mse,
        "RMSE": np.sqrt(mse)
    }


def rule_statistics(model):

    rules = model["Rules"]

    supported = int(
        (
            rules["Support_Status"]
            == "Data_Supported"
        ).sum()
    )

    weak = int(
        (
            rules["Support_Status"]
            == "Weak_Support"
        ).sum()
    )

    unsupported = int(
        (
            rules["Support_Status"]
            == "Unsupported"
        ).sum()
    )

    assert (
        supported + weak + unsupported
        == len(rules)
    )

    return {

        "Supported_Rules": supported,

        "Weak_Rules": weak,

        "Unsupported_Rules": unsupported,

        "Unsupported_Rate":
            unsupported / len(rules),

        "Weak_Rate":
            weak / len(rules),

        **model["Audit"]
    }


# ==========================================
# 2. VERI VE ADAY MODELLER
# ==========================================

df = rg.load_data()

y = df["y4"].to_numpy(dtype=float)

groups = df["x4"].to_numpy()

assert len(df) == 402

candidates = mf.candidate_models()

candidate_map = {
    c["Model_ID"]: c
    for c in candidates
}

assert len(candidates) == 36

outer_splits = pd.read_csv(
    ROOT / "results"
    / "10_outer_splits.csv"
)

inner_splits = pd.read_csv(
    ROOT / "results"
    / "11_inner_splits.csv"
)

ARCHITECTURES = [

    "Single_3",
    "Single_5",
    "Double_3x3",
    "Double_5x3"
]


# ==========================================
# 3. IC CV ADAY DEGERLENDIRMESI
# ==========================================

def evaluate_candidates(splits):

    records = []

    detail_records = []

    for number, candidate in enumerate(
        candidates,
        start=1
    ):

        actual_all = []

        predicted_all = []

        fold_records = []

        for fold, (train_idx, val_idx) in enumerate(
            splits, start=1
        ):

            assert set(
                groups[train_idx]
            ).isdisjoint(
                set(groups[val_idx])
            )

            train = df.iloc[train_idx]

            validation = df.iloc[val_idx]

            # Merkezler ve kurallar
            # yalnizca egitimden elde edilir.

            model = rg.generate_rules(
                train,
                candidate
            )

            predicted = ms.predict_dataframe(
                model,
                validation
            )

            actual = validation[
                "y4"
            ].to_numpy()

            actual_all.extend(actual)

            predicted_all.extend(predicted)

            result = {

                "Inner_Fold": fold,

                "Model_ID":
                    candidate["Model_ID"],

                **metrics(
                    actual,
                    predicted
                ),

                **rule_statistics(model)
            }

            fold_records.append(result)

            detail_records.append(result)

        fold_df = pd.DataFrame(
            fold_records
        )

        record = {

            **candidate,

            **metrics(
                actual_all,
                predicted_all
            ),

            "Fold_RMSE_Mean":
                fold_df["RMSE"].mean(),

            "Fold_RMSE_STD":
                fold_df["RMSE"].std(ddof=1),

            "Mean_Unsupported_Rate":
                fold_df[
                    "Unsupported_Rate"
                ].mean(),

            "Mean_Weak_Rate":
                fold_df[
                    "Weak_Rate"
                ].mean(),

            "Mean_Own_Order_Violations":
                fold_df[
                    "Own_Order_Violations"
                ].mean(),

            "Mean_Other_Order_Violations":
                fold_df[
                    "Other_Order_Violations"
                ].mean()
        }

        records.append(record)

        print(

            f"{number:02d}/36 "

            f"{candidate['Model_ID']:48s}"

            f" | RMSE={record['RMSE']:.4f}"

            f" | R2={record['R2']:.4f}"
        )

    return (

        pd.DataFrame(records),

        pd.DataFrame(detail_records)
    )


# ==========================================
# 4. MODEL SECIM POLITIKASI
# ==========================================

def select_model(table):

    best_rmse = table["RMSE"].min()

    threshold = (
        best_rmse * (1 + RMSE_TOLERANCE)
    )

    eligible = table.loc[

        table["RMSE"] <= threshold

    ].copy()

    # Yuzde 5 yakinlik icinde:
    # 1. Daha az kural
    # 2. Daha az desteksiz kural
    # 3. Daha az zayif kural
    # 4. Daha dusuk RMSE

    selected = eligible.sort_values(

        [

            "Rule_Count",

            "Mean_Unsupported_Rate",

            "Mean_Weak_Rate",

            "RMSE",

            "Model_ID"
        ]

    ).iloc[0]

    return selected


# ==========================================
# 5. NESTED GROUP CROSS VALIDATION
# ==========================================

all_inner_results = []

all_inner_details = []

all_selections = []

outer_performance = []

all_predictions = []

all_selected_rules = []

all_surface_audits = []


for outer_fold in range(1, 6):

    section(
        f"DIS KAT {outer_fold}/5"
    )

    dev_idx = outer_splits.loc[

        (
            outer_splits["Outer_Fold"]
            == outer_fold
        )

        & (
            outer_splits["Split"]
            == "Development"
        ),

        "Row_Index"

    ].to_numpy(dtype=int)

    test_idx = outer_splits.loc[

        (
            outer_splits["Outer_Fold"]
            == outer_fold
        )

        & (
            outer_splits["Split"]
            == "Evaluation"
        ),

        "Row_Index"

    ].to_numpy(dtype=int)

    assert set(
        groups[dev_idx]
    ).isdisjoint(
        set(groups[test_idx])
    )

    fold_splits = []

    for inner_fold in range(1, 4):

        current = inner_splits.loc[

            (
                inner_splits["Outer_Fold"]
                == outer_fold
            )

            & (
                inner_splits["Inner_Fold"]
                == inner_fold
            )
        ]

        tr = current.loc[

            current["Split"] == "Training",

            "Row_Index"

        ].to_numpy(dtype=int)

        va = current.loc[

            current["Split"] == "Validation",

            "Row_Index"

        ].to_numpy(dtype=int)

        assert set(tr).isdisjoint(test_idx)

        assert set(va).isdisjoint(test_idx)

        assert set(tr).isdisjoint(va)

        assert set(tr) | set(va) == set(dev_idx)

        fold_splits.append((tr, va))

    print("Gelistirme:", len(dev_idx))

    print("Dis degerlendirme:", len(test_idx))

    print("Grup cakismasi: YOK")

    inner_table, detail_table = (
        evaluate_candidates(fold_splits)
    )

    inner_table.insert(
        0, "Outer_Fold", outer_fold
    )

    detail_table.insert(
        0, "Outer_Fold", outer_fold
    )

    all_inner_results.append(inner_table)

    all_inner_details.append(detail_table)


    # ======================================
    # 6. HER MIMARIDEN EN IYI MODELI SEC
    # ======================================

    selected_models = {}

    for architecture in ARCHITECTURES:

        subset = inner_table.loc[

            inner_table["Architecture"]
            == architecture

        ]

        selected_models[architecture] = (
            select_model(subset)
        )

    # Tek ve iki girisli en iyi aileler.

    selected_models["Best_Single"] = (
        select_model(
            inner_table.loc[
                ~inner_table["Use_Other"]
            ]
        )
    )

    selected_models["Best_Double"] = (
        select_model(
            inner_table.loc[
                inner_table["Use_Other"]
            ]
        )
    )

    # Tum adaylar arasindan genel secim.

    selected_models["Overall_Selected"] = (
        select_model(inner_table)
    )

    section("IC CV ILE SECILEN MODELLER")

    for name, selected in (
        selected_models.items()
    ):

        print(

            name,

            "->",

            selected["Model_ID"],

            "| RMSE:",

            round(selected["RMSE"], 6)
        )

        all_selections.append({

            "Outer_Fold": outer_fold,

            "Model": name,

            "Selected_ID":
                selected["Model_ID"],

            "Rule_Count":
                selected["Rule_Count"],

            "Inner_RMSE":
                selected["RMSE"],

            "Inner_R2":
                selected["R2"],

            "Mean_Unsupported_Rate":
                selected[
                    "Mean_Unsupported_Rate"
                ],

            "Mean_Weak_Rate":
                selected[
                    "Mean_Weak_Rate"
                ]
        })


    # ======================================
    # 7. DIS DEGERLENDIRME
    # ======================================

    section("DIS KAT PERFORMANSI")

    dev_data = df.iloc[dev_idx]

    test_data = df.iloc[test_idx]

    actual = test_data[
        "y4"
    ].to_numpy()

    # Ayni aday tekrar secilirse
    # yeniden hesaplamamak icin.

    cache = {}

    for name, selected in (
        selected_models.items()
    ):

        model_id = selected["Model_ID"]

        candidate = candidate_map[model_id]

        if model_id not in cache:

            model = rg.generate_rules(
                dev_data,
                candidate
            )

            predicted = (
                ms.predict_dataframe(
                    model,
                    test_data
                )
            )

            X, Y, Z, surface_audit = (
                ms.control_surface(model)
            )

            cache[model_id] = (
                model,
                predicted,
                surface_audit
            )

        model, predicted, surface_audit = (
            cache[model_id]
        )

        scores = metrics(
            actual,
            predicted
        )

        outer_performance.append({

            "Outer_Fold": outer_fold,

            "Model": name,

            "Selected_ID": model_id,

            "Samples": len(test_data),

            "Rule_Count":
                candidate["Rule_Count"],

            **scores,

            **rule_statistics(model)
        })

        all_surface_audits.append({

            "Outer_Fold": outer_fold,

            "Model": name,

            "Selected_ID": model_id,

            **surface_audit
        })

        rules = model["Rules"].copy()

        rules.insert(
            0, "Model", name
        )

        rules.insert(
            0, "Outer_Fold", outer_fold
        )

        all_selected_rules.append(rules)

        for idx, prediction in zip(
            test_idx,
            predicted
        ):

            all_predictions.append({

                "Outer_Fold":
                    outer_fold,

                "Row_Index": idx,

                "Model": name,

                "Selected_ID": model_id,

                "Actual": y[idx],

                "Predicted": prediction
            })

        print(

            f"{name:20s}"

            f" | R2={scores['R2']:.6f}"

            f" | MAE={scores['MAE']:.6f}"

            f" | RMSE={scores['RMSE']:.6f}"
        )


# ==========================================
# 8. SONUCLARI KAYDET
# ==========================================

inner_results_df = pd.concat(
    all_inner_results,
    ignore_index=True
)

inner_details_df = pd.concat(
    all_inner_details,
    ignore_index=True
)

selection_df = pd.DataFrame(
    all_selections
)

outer_df = pd.DataFrame(
    outer_performance
)

predictions_df = pd.DataFrame(
    all_predictions
)

surface_df = pd.DataFrame(
    all_surface_audits
)

rules_df = pd.concat(
    all_selected_rules,
    ignore_index=True
)

save_table(
    inner_results_df,
    "33_inner_candidate_results.csv"
)

save_table(
    inner_details_df,
    "34_inner_fold_details.csv"
)

save_table(
    selection_df,
    "35_selected_models_per_fold.csv"
)

save_table(
    outer_df,
    "36_outer_fold_performance.csv"
)

save_table(
    predictions_df,
    "37_mamdani_oof_predictions.csv"
)

save_table(
    surface_df,
    "38_surface_audits.csv"
)

save_table(
    rules_df,
    "39_selected_fold_rules.csv"
)


# ==========================================
# 9. BIRLESTIRILMIS DIS CV SONUCLARI
# ==========================================

summary_records = []

for name, group in (
    predictions_df.groupby("Model")
):

    assert len(group) == len(df)

    assert (
        group["Row_Index"].nunique()
        == len(df)
    )

    fold_data = outer_df.loc[

        outer_df["Model"] == name

    ]

    summary_records.append({

        "Model": name,

        "Samples": len(group),

        **metrics(

            group["Actual"],

            group["Predicted"]
        ),

        "Fold_RMSE_Mean":
            fold_data["RMSE"].mean(),

        "Fold_RMSE_STD":
            fold_data["RMSE"].std(ddof=1),

        "Fold_R2_Mean":
            fold_data["R2"].mean(),

        "Fold_R2_STD":
            fold_data["R2"].std(ddof=1),

        "Mean_Rule_Count":
            fold_data["Rule_Count"].mean(),

        "Mean_Unsupported_Rate":
            fold_data[
                "Unsupported_Rate"
            ].mean(),

        "Mean_Weak_Rate":
            fold_data["Weak_Rate"].mean()
    })

summary = pd.DataFrame(
    summary_records
).sort_values("RMSE")

save_table(
    summary,
    "40_mamdani_nested_cv_summary.csv"
)

section("MAMDANI MODELLERI - DIS CV SONUCLARI")

print(

    summary.round(6)

    .to_string(index=False)
)


# ==========================================
# 10. RANDOM FOREST ILE KARSILASTIRMA
# ==========================================

rf_predictions = pd.read_csv(
    ROOT / "results"
    / "15_oof_predictions.csv"
)

# Ayni dis degerlendirme satirlari
# kullanildigini dogrula.

expected_folds = outer_splits.loc[

    outer_splits["Split"] == "Evaluation",

    ["Row_Index", "Outer_Fold"]

].sort_values("Row_Index")

comparison_models = [

    "RF_x4",

    "RF_x4_Other",

    "RF_All_Original",

    "Mean_Baseline"
]

comparison_records = []

for name in comparison_models:

    data = rf_predictions.loc[

        rf_predictions["Model"] == name

    ].sort_values("Row_Index")

    assert len(data) == 402

    assert np.array_equal(

        data["Row_Index"].to_numpy(),

        expected_folds["Row_Index"].to_numpy()
    )

    assert np.array_equal(

        data["Outer_Fold"].to_numpy(),

        expected_folds["Outer_Fold"].to_numpy()
    )

    assert np.allclose(

        data["Actual"],

        y[data["Row_Index"].to_numpy(dtype=int)]
    )

    comparison_records.append({

        "Model": name,

        "Type": "Reference",

        **metrics(

            data["Actual"],

            data["Predicted"]
        )
    })

for name in [

    "Single_3",

    "Single_5",

    "Double_3x3",

    "Double_5x3",

    "Best_Single",

    "Best_Double",

    "Overall_Selected"
]:

    data = predictions_df.loc[

        predictions_df["Model"] == name

    ]

    comparison_records.append({

        "Model": name,

        "Type": "Mamdani",

        **metrics(

            data["Actual"],

            data["Predicted"]
        )
    })

comparison = pd.DataFrame(
    comparison_records
).sort_values("RMSE")

save_table(
    comparison,
    "41_reference_model_comparison.csv"
)

section("TUM MODELLERIN KARSILASTIRILMASI")

print(

    comparison.round(6)

    .to_string(index=False)
)


# ==========================================
# 11. MIMARI SECIM KARARLILIGI
# ==========================================

stability = (

    selection_df.groupby(

        ["Model", "Selected_ID"]
    )

    .size()

    .reset_index(
        name="Selected_Folds"
    )

    .sort_values(
        ["Model", "Selected_Folds"],
        ascending=[True, False]
    )
)

save_table(
    stability,
    "42_model_selection_stability.csv"
)

section("MODEL SECIM KARARLILIGI")

print(

    stability.to_string(index=False)
)


# ==========================================
# 12. SURE GRUPLARINA GORE HATALAR
# ==========================================

predictions_df["Absolute_Error"] = np.abs(

    predictions_df["Actual"]

    - predictions_df["Predicted"]
)

predictions_df["Error"] = (

    predictions_df["Actual"]

    - predictions_df["Predicted"]
)

predictions_df["Duration_Group"] = pd.cut(

    predictions_df["Actual"],

    bins=[-np.inf, 9, 15, np.inf],

    labels=["8-9", "10-15", "16+"]
)

duration_errors = (

    predictions_df.groupby(

        ["Model", "Duration_Group"],

        observed=True
    )

    .agg(

        Samples=("Actual", "size"),

        Actual_Mean=("Actual", "mean"),

        Predicted_Mean=("Predicted", "mean"),

        MAE=("Absolute_Error", "mean"),

        Mean_Error=("Error", "mean")
    )

    .reset_index()
)

save_table(
    duration_errors,
    "43_duration_group_errors.csv"
)

section("SURE GRUPLARINA GORE HATALAR")

print(

    duration_errors.loc[

        duration_errors["Model"].isin([

            "Best_Single",

            "Best_Double",

            "Overall_Selected"
        ])

    ].round(6).to_string(index=False)
)


# ==========================================
# 13. HATA ESIKLERI
# ==========================================

threshold_records = []

for name, group in (
    predictions_df.groupby("Model")
):

    errors = group[
        "Absolute_Error"
    ].to_numpy()

    for threshold in [0.5, 1, 2, 3]:

        threshold_records.append({

            "Model": name,

            "Threshold": threshold,

            "Samples":
                int((errors <= threshold).sum()),

            "Percentage":
                100 * (errors <= threshold).mean()
        })

threshold_df = pd.DataFrame(
    threshold_records
)

save_table(
    threshold_df,
    "44_error_thresholds.csv"
)


# ==========================================
# 14. KONTROL YUZEYI GENEL OZETI
# ==========================================

surface_summary = (

    surface_df.groupby("Model")

    .agg(

        Total_NaN=("NaN_Count", "sum"),

        Minimum_Output=(
            "Minimum_Output", "min"
        ),

        Maximum_Output=(
            "Maximum_Output", "max"
        ),

        Own_Decreasing_Mean=(
            "Own_Decreasing_Percentage",
            "mean"
        ),

        Own_Max_Decrease=(
            "Own_Max_Decrease", "max"
        ),

        Other_Decreasing_Mean=(
            "Other_Decreasing_Percentage",
            "mean"
        ),

        Other_Max_Decrease=(
            "Other_Max_Decrease", "max"
        )
    )

    .reset_index()
)

save_table(

    surface_summary,

    "45_surface_audit_summary.csv"
)

section("KONTROL YUZEYI GENEL DENETIMI")

print(

    surface_summary.round(6)

    .to_string(index=False)
)


# ==========================================
# 15. NIHAI MODEL ADAYININ BELIRLENMESI
# ==========================================

# Dis kat puanlarini kullanarak
# tek bir parametre seti secmiyoruz.
#
# Tum veri uzerinde grup tabanli CV
# ile ayni model secim politikasini
# yeniden uyguluyoruz.
#
# Bu asama nihai sistemin parametre
# secimidir, bagimsiz test degildir.

section("NIHAI MODEL ADAYI SECIMI")

final_cv = GroupKFold(
    n_splits=3
)

final_splits = list(

    final_cv.split(
        df,
        y,
        groups=groups
    )
)

final_candidates, final_details = (
    evaluate_candidates(final_splits)
)

save_table(

    final_candidates.sort_values("RMSE"),

    "46_final_candidate_selection.csv"
)

save_table(

    final_details,

    "47_final_selection_fold_details.csv"
)

recommended = select_model(
    final_candidates
)

recommended_double = select_model(

    final_candidates.loc[
        final_candidates["Use_Other"]
    ]
)

recommended_single = select_model(

    final_candidates.loc[
        ~final_candidates["Use_Other"]
    ]
)

recommendations = {

    "Overall":

        candidate_map[
            recommended["Model_ID"]
        ],

    "Best_Double":

        candidate_map[
            recommended_double["Model_ID"]
        ],

    "Best_Single":

        candidate_map[
            recommended_single["Model_ID"]
        ],

    "Selection_Policy": {

        "Primary_Metric": "RMSE",

        "RMSE_Tolerance": RMSE_TOLERANCE,

        "Tie_Breakers": [

            "Rule_Count",

            "Unsupported_Rate",

            "Weak_Rate",

            "RMSE"
        ]
    }
}

with open(

    RESULTS / "48_recommended_models.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        recommendations,

        file,

        indent=4,

        ensure_ascii=False
    )

print("\nGENEL MODEL ADAYI")

print(

    recommended[

        [

            "Model_ID",

            "Rule_Count",

            "R2",

            "MAE",

            "RMSE",

            "Mean_Unsupported_Rate",

            "Mean_Weak_Rate"
        ]

    ].to_string()
)

print("\nEN IYI IKI GIRISLI ADAY")

print(

    recommended_double[

        [

            "Model_ID",

            "Rule_Count",

            "R2",

            "MAE",

            "RMSE",

            "Mean_Unsupported_Rate",

            "Mean_Weak_Rate"
        ]

    ].to_string()
)

print("\nEN IYI TEK GIRISLI ADAY")

print(

    recommended_single[

        [

            "Model_ID",

            "Rule_Count",

            "R2",

            "MAE",

            "RMSE"
        ]

    ].to_string()
)


# ==========================================
# 16. GRAFIKLER
# ==========================================

# Grafik 1: Mamdani mimarileri

plot_data = summary.loc[

    summary["Model"].isin(
        ARCHITECTURES
    )

].sort_values(
    "RMSE",
    ascending=False
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

bars = ax.barh(

    plot_data["Model"],

    plot_data["RMSE"],

    color="#3268A2"
)

ax.bar_label(

    bars,

    fmt="%.4f",

    padding=4
)

ax.set_xlabel("Dis CV RMSE (s)")

ax.set_title(
    "Mamdani Mimarilerinin Karsilastirilmasi"
)

ax.margins(x=0.2)

ax.grid(axis="x", alpha=0.2)

save_figure(

    fig,

    "01_architecture_comparison.png"
)


# Grafik 2: Referans karsilastirmasi

plot_data = comparison.loc[

    comparison["Model"].isin([

        "RF_x4",

        "RF_x4_Other",

        "RF_All_Original",

        "Mean_Baseline",

        "Best_Single",

        "Best_Double",

        "Overall_Selected"
    ])

].sort_values(

    "RMSE",

    ascending=False
)

fig, ax = plt.subplots(
    figsize=(11, 7)
)

colors = [

    "#29976D" if t == "Mamdani"

    else "#8BA6BF"

    for t in plot_data["Type"]
]

bars = ax.barh(

    plot_data["Model"],

    plot_data["RMSE"],

    color=colors
)

ax.bar_label(

    bars,

    fmt="%.4f",

    padding=4
)

ax.set_xlabel("Dis CV RMSE (s)")

ax.set_title("Referans Model Karsilastirmasi")

ax.margins(x=0.2)

ax.grid(axis="x", alpha=0.2)

save_figure(

    fig,

    "02_reference_comparison.png"
)


# Grafik 3: Gercek ve tahmini sureler

selected_predictions = predictions_df.loc[

    predictions_df["Model"]
    == "Overall_Selected"

]

fig, ax = plt.subplots(
    figsize=(7, 7)
)

ax.scatter(

    selected_predictions["Actual"],

    selected_predictions["Predicted"],

    alpha=0.5,

    color="#3268A2"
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

ax.set_xlabel("Referans yesil sure (s)")

ax.set_ylabel("Tahmini yesil sure (s)")

ax.set_title(
    "Dis Kat Tahminleri - Genel Model Secimi"
)

ax.legend()

ax.grid(alpha=0.2)

save_figure(

    fig,

    "03_oof_actual_vs_predicted.png"
)


# Grafik 4: Hata dagilimi

fig, ax = plt.subplots(
    figsize=(10, 5)
)

ax.hist(

    selected_predictions["Error"],

    bins=25,

    color="#3268A2",

    edgecolor="white"
)

ax.axvline(
    0,
    color="black",
    linestyle="--"
)

ax.set_xlabel(
    "Referans - Tahmin (s)"
)

ax.set_ylabel("Ornek Sayisi")

ax.set_title("Dis Kat Tahmin Hatalari")

save_figure(

    fig,

    "04_error_distribution.png"
)


# Grafik 5: Sure gruplarina gore hata

plot_data = duration_errors.loc[

    duration_errors["Model"].isin([

        "Best_Single",

        "Best_Double"
    ])

].pivot(

    index="Duration_Group",

    columns="Model",

    values="MAE"
)

ax = plot_data.plot(

    kind="bar",

    figsize=(9, 6),

    color=["#29976D", "#8BA6BF"]
)

ax.set_xlabel("Yesil Sure Grubu")

ax.set_ylabel("MAE (s)")

ax.set_title("Sure Gruplarina Gore Tahmin Hatasi")

ax.tick_params(
    axis="x",
    rotation=0
)

save_figure(

    ax.get_figure(),

    "05_duration_group_errors.png"
)


# Grafik 6: Katlar arasi performans

plot_data = outer_df.loc[

    outer_df["Model"].isin(
        ARCHITECTURES
    )

]

fig, ax = plt.subplots(
    figsize=(10, 6)
)

for architecture in ARCHITECTURES:

    data = plot_data.loc[

        plot_data["Model"]
        == architecture

    ].sort_values("Outer_Fold")

    ax.plot(

        data["Outer_Fold"],

        data["RMSE"],

        marker="o",

        label=architecture
    )

ax.set_xticks(
    range(1, 6)
)

ax.set_xlabel("Dis Kat")

ax.set_ylabel("RMSE (s)")

ax.set_title(
    "Katlar Arasi Mamdani Performansi"
)

ax.legend()

ax.grid(alpha=0.2)

save_figure(

    fig,

    "06_fold_performance.png"
)


# ==========================================
# 17. SON KONTROLLER
# ==========================================

section("DENEYSEL DOGRULAMA")

assert len(inner_results_df) == (
    5 * 36
)

assert len(inner_details_df) == (
    5 * 3 * 36
)

assert len(final_details) == (
    3 * 36
)

assert len(outer_df) == (
    5 * 7
)

assert surface_df[
    "NaN_Count"
].sum() == 0

for name, group in (
    predictions_df.groupby("Model")
):

    assert len(group) == 402

    assert (
        group["Row_Index"].nunique()
        == 402
    )

print("Dis kat sayisi: 5")

print("Ic kat sayisi: 3")

print("Aday model sayisi: 36")

print("Nested CV model kurulumu: 540")

print("Nihai secim CV kurulumu: 108")

print("Grup cakismasi: YOK")

print("Her ornek bir kez dis katta kullanildi.")

print("Bos tahmin: YOK")

print(
    "Uyelik merkezleri ve kurallar "
    "her egitim katinda yeniden kuruldu."
)

print(
    "Dis kat sonuclari "
    "ic model seciminde kullanilmadi."
)

print(
    "\nNot: Veri seti daha once "
    "incelenmistir."
)

print(
    "Bu nedenle bagimsiz bir "
    "dis veri testi degildir."
)

section("ASAMA 6 TAMAMLANDI")

print(

    "Genel model adayi:",

    recommended["Model_ID"]
)

print(

    "Iki girisli model adayi:",

    recommended_double["Model_ID"]
)

print(

    "Tek girisli model adayi:",

    recommended_single["Model_ID"]
)

print("\nTablolar:", RESULTS)

print("Grafikler:", FIGURES)

print(
    "\nNihai model henuz "
    "tum veriyle kurulup kaydedilmedi."
)
