
"""
ASAMA 2
Ozellik Secimi ve Nested Group Cross-Validation

Dis CV: 5 kat
Ic CV: 3 kat
Gruplama: x4

Random Forest yalnizca ozellik secimi
ve referans model amaciyla kullanilir.
"""

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)


# ==========================================
# 1. DOSYA YOLLARI
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

SEED = 42

plt.rcParams["savefig.dpi"] = 300


def section(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def save_table(df, name):
    df.to_csv(
        RESULTS / name,
        index=False,
        encoding="utf-8-sig"
    )


# ==========================================
# 2. VERI SETI
# ==========================================

df = pd.read_csv(
    ROOT / "data" / "VehicleArrivals.csv"
)

assert df.shape == (402, 8)
assert not df.isna().any().any()

df["Other_Traffic"] = (
    df["x1"] + df["x2"] + df["x3"]
)

df["Total_Traffic"] = (
    df["Other_Traffic"] + df["x4"]
)

df["Lane4_Share"] = np.divide(
    df["x4"].to_numpy(dtype=float),
    df["Total_Traffic"].to_numpy(dtype=float),
    out=np.zeros(len(df)),
    where=df["Total_Traffic"].to_numpy() > 0
)

FEATURES = [
    "x1",
    "x2",
    "x3",
    "x4",
    "Other_Traffic",
    "Total_Traffic",
    "Lane4_Share"
]

y = df["y4"].to_numpy(dtype=float)

groups = df["x4"].to_numpy()

assert len(np.unique(groups)) == 199


# ==========================================
# 3. ADAY OZELLIK KOMBINASYONLARI
# ==========================================

candidates = (
    list(combinations(FEATURES, 1))
    + list(combinations(FEATURES, 2))
    + [("x1", "x2", "x3", "x4")]
)

assert len(candidates) == 29

section("ADAY OZELLIK KOMBINASYONLARI")

print("Tek girisli aday: 7")
print("Iki girisli aday: 21")
print("Dort girisli referans: 1")
print("Toplam aday:", len(candidates))

X_candidates = {
    subset: df[list(subset)].to_numpy()
    for subset in candidates
}


# ==========================================
# 4. MODEL VE METRIKLER
# ==========================================

def create_model():

    return RandomForestRegressor(
        n_estimators=100,
        random_state=SEED,
        min_samples_leaf=1,
        n_jobs=-1
    )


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


# ==========================================
# 5. DIS CAPRAZ DOGRULAMA
# ==========================================

outer_cv = GroupKFold(n_splits=5)

outer_splits = list(
    outer_cv.split(
        df,
        y,
        groups=groups
    )
)

outer_split_records = []
inner_split_records = []
inner_results = []
selection_results = []
outer_results = []
prediction_records = []


# Sabit referans mimarileri

FIXED_MODELS = {
    "RF_x4": ("x4",),

    "RF_x4_Other": (
        "x4",
        "Other_Traffic"
    ),

    "RF_All_Original": (
        "x1", "x2", "x3", "x4"
    )
}


# ==========================================
# 6. NESTED CROSS-VALIDATION
# ==========================================

for fold, (dev_idx, test_idx) in enumerate(
    outer_splits, start=1
):

    section(f"DIS KAT {fold}/5")

    # Grup cakismasi kontrolu

    dev_groups = set(groups[dev_idx])
    test_groups = set(groups[test_idx])

    assert dev_groups.isdisjoint(
        test_groups
    )

    print("Gelistirme:", len(dev_idx))
    print("Degerlendirme:", len(test_idx))
    print("x4 grup cakismasi: YOK")

    # Iki girisli cakisma kontrolu

    dev_pairs = set(
        zip(
            df.iloc[dev_idx]["x4"],
            df.iloc[dev_idx]["Other_Traffic"]
        )
    )

    test_pairs = set(
        zip(
            df.iloc[test_idx]["x4"],
            df.iloc[test_idx]["Other_Traffic"]
        )
    )

    assert dev_pairs.isdisjoint(test_pairs)

    print("Iki girisli cakisma: YOK")

    for idx in dev_idx:

        outer_split_records.append({
            "Outer_Fold": fold,
            "Row_Index": idx,
            "Group": groups[idx],
            "Split": "Development"
        })

    for idx in test_idx:

        outer_split_records.append({
            "Outer_Fold": fold,
            "Row_Index": idx,
            "Group": groups[idx],
            "Split": "Evaluation"
        })


    # ======================================
    # 7. IC CAPRAZ DOGRULAMA
    # ======================================

    inner_cv = GroupKFold(n_splits=3)

    inner_splits = []

    for inner_fold, (tr, va) in enumerate(
        inner_cv.split(
            df.iloc[dev_idx],
            y[dev_idx],
            groups=groups[dev_idx]
        ),
        start=1
    ):

        train_idx = dev_idx[tr]
        val_idx = dev_idx[va]

        assert set(
            groups[train_idx]
        ).isdisjoint(
            set(groups[val_idx])
        )

        assert set(train_idx).isdisjoint(
            test_idx
        )

        assert set(val_idx).isdisjoint(
            test_idx
        )

        inner_splits.append(
            (train_idx, val_idx)
        )

        for idx in train_idx:

            inner_split_records.append({
                "Outer_Fold": fold,
                "Inner_Fold": inner_fold,
                "Row_Index": idx,
                "Group": groups[idx],
                "Split": "Training"
            })

        for idx in val_idx:

            inner_split_records.append({
                "Outer_Fold": fold,
                "Inner_Fold": inner_fold,
                "Row_Index": idx,
                "Group": groups[idx],
                "Split": "Validation"
            })


    # ======================================
    # 8. 29 ADAYI IC KATLARDA DEGERLENDIR
    # ======================================

    fold_candidates = []

    for number, subset in enumerate(
        candidates, start=1
    ):

        X = X_candidates[subset]

        all_actual = []
        all_predicted = []
        fold_rmse = []

        for train_idx, val_idx in inner_splits:

            model = create_model()

            model.fit(
                X[train_idx],
                y[train_idx]
            )

            predicted = model.predict(
                X[val_idx]
            )

            all_actual.extend(
                y[val_idx]
            )

            all_predicted.extend(
                predicted
            )

            fold_rmse.append(
                np.sqrt(
                    mean_squared_error(
                        y[val_idx],
                        predicted
                    )
                )
            )

        record = {
            "Outer_Fold": fold,
            "Features": " + ".join(subset),
            "Feature_Count": len(subset),
            **metrics(
                all_actual,
                all_predicted
            ),
            "Fold_RMSE_Mean":
                np.mean(fold_rmse),
            "Fold_RMSE_STD":
                np.std(fold_rmse, ddof=1)
        }

        inner_results.append(record)

        fold_candidates.append(
            (subset, record["RMSE"])
        )

        print(
            f"  {number:02d}/29 "
            f"{' + '.join(subset):35s} "
            f"RMSE={record['RMSE']:.4f}"
        )


    # ======================================
    # 9. EN IYI OZELLIKLERI SEC
    # ======================================

    best_single = min(
        [
            item for item in fold_candidates
            if len(item[0]) == 1
        ],
        key=lambda item: item[1]
    )

    best_pair = min(
        [
            item for item in fold_candidates
            if len(item[0]) == 2
        ],
        key=lambda item: item[1]
    )

    # Secim sadece ic dogrulama ile yapilir.

    for name, best in [
        ("Best_Single", best_single),
        ("Best_Pair", best_pair)
    ]:

        selection_results.append({
            "Outer_Fold": fold,
            "Selection_Type": name,
            "Features": " + ".join(best[0]),
            "Inner_RMSE": best[1]
        })

    print("\nEn iyi tek giris:", best_single)
    print("En iyi iki giris:", best_pair)


    # ======================================
    # 10. DIS KAT DEGERLENDIRMESI
    # ======================================

    models = {
        **FIXED_MODELS,
        "RF_Selected_Single": best_single[0],
        "RF_Selected_Pair": best_pair[0]
    }

    for name, subset in models.items():

        X = X_candidates[subset]

        model = create_model()

        model.fit(
            X[dev_idx],
            y[dev_idx]
        )

        predicted = model.predict(
            X[test_idx]
        )

        outer_results.append({
            "Outer_Fold": fold,
            "Model": name,
            "Features": " + ".join(subset),
            "Samples": len(test_idx),
            **metrics(
                y[test_idx],
                predicted
            )
        })

        for idx, pred in zip(
            test_idx,
            predicted
        ):

            prediction_records.append({
                "Outer_Fold": fold,
                "Row_Index": idx,
                "Model": name,
                "Actual": y[idx],
                "Predicted": pred
            })


    # Basit ortalama referansi

    mean_prediction = np.full(
        len(test_idx),
        y[dev_idx].mean()
    )

    outer_results.append({
        "Outer_Fold": fold,
        "Model": "Mean_Baseline",
        "Features": "None",
        "Samples": len(test_idx),
        **metrics(
            y[test_idx],
            mean_prediction
        )
    })

    for idx, pred in zip(
        test_idx,
        mean_prediction
    ):

        prediction_records.append({
            "Outer_Fold": fold,
            "Row_Index": idx,
            "Model": "Mean_Baseline",
            "Actual": y[idx],
            "Predicted": pred
        })


# ==========================================
# 11. SONUCLARI KAYDET
# ==========================================

outer_split_df = pd.DataFrame(
    outer_split_records
)

inner_split_df = pd.DataFrame(
    inner_split_records
)

inner_df = pd.DataFrame(inner_results)

selection_df = pd.DataFrame(
    selection_results
)

outer_df = pd.DataFrame(outer_results)

predictions_df = pd.DataFrame(
    prediction_records
)

save_table(
    outer_split_df,
    "10_outer_splits.csv"
)

save_table(
    inner_split_df,
    "11_inner_splits.csv"
)

save_table(
    inner_df,
    "12_feature_selection_inner_cv.csv"
)

save_table(
    selection_df,
    "13_selected_features_per_fold.csv"
)

save_table(
    outer_df,
    "14_outer_fold_performance.csv"
)

save_table(
    predictions_df,
    "15_oof_predictions.csv"
)


# ==========================================
# 12. OZELLIK SECIMI KARARLILIGI
# ==========================================

stability = (
    selection_df
    .groupby(
        ["Selection_Type", "Features"]
    )
    .size()
    .reset_index(name="Selected_Folds")
    .sort_values(
        "Selected_Folds",
        ascending=False
    )
)

stability["Selection_Percentage"] = (
    100 * stability["Selected_Folds"] / 5
)

save_table(
    stability,
    "16_feature_selection_stability.csv"
)

section("OZELLIK SECIMI KARARLILIGI")

print(
    stability.to_string(index=False)
)


# ==========================================
# 13. IC CV GENEL OZETI
# ==========================================

candidate_summary = (
    inner_df.groupby(
        ["Features", "Feature_Count"]
    )
    .agg(
        Inner_RMSE_Mean=("RMSE", "mean"),
        Inner_RMSE_STD=("RMSE", "std"),
        Inner_R2_Mean=("R2", "mean"),
        Inner_MAE_Mean=("MAE", "mean")
    )
    .reset_index()
    .sort_values("Inner_RMSE_Mean")
)

save_table(
    candidate_summary,
    "17_feature_combinations_summary.csv"
)

section("EN BASARILI 10 OZELLIK KOMBINASYONU")

print(
    candidate_summary.head(10)
    .round(6)
    .to_string(index=False)
)


# ==========================================
# 14. BIRLESTIRILMIS DIS KAT SONUCLARI
# ==========================================

summary_records = []

for model_name, group in (
    predictions_df.groupby("Model")
):

    # Her ornek dis katta tam bir kez
    # degerlendirilmis olmalidir.

    assert len(group) == len(df)

    assert group["Row_Index"].nunique() == len(df)

    fold_metrics = outer_df[
        outer_df["Model"] == model_name
    ]

    summary_records.append({
        "Model": model_name,
        "Samples": len(group),

        **metrics(
            group["Actual"],
            group["Predicted"]
        ),

        "Fold_R2_Mean":
            fold_metrics["R2"].mean(),

        "Fold_R2_STD":
            fold_metrics["R2"].std(),

        "Fold_RMSE_Mean":
            fold_metrics["RMSE"].mean(),

        "Fold_RMSE_STD":
            fold_metrics["RMSE"].std()
    })

summary = (
    pd.DataFrame(summary_records)
    .sort_values("RMSE")
)

save_table(
    summary,
    "18_nested_cv_performance.csv"
)

section("NIHAI DIS CV SONUCLARI")

print(
    summary.round(6)
    .to_string(index=False)
)


# ==========================================
# 15. GRAFIKLER
# ==========================================

top10 = (
    candidate_summary
    .head(10)
    .sort_values(
        "Inner_RMSE_Mean",
        ascending=False
    )
)

fig, ax = plt.subplots(figsize=(11, 7))

ax.barh(
    top10["Features"],
    top10["Inner_RMSE_Mean"],
    xerr=top10["Inner_RMSE_STD"],
    color="#3268A2",
    capsize=3
)

ax.set_xlabel("Ic CV RMSE (s)")
ax.set_title("En Basarili 10 Ozellik Kombinasyonu")
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIGURES / "07_feature_comparison.png"
)

plt.close(fig)


# Ozellik secimi kararliligi

stability_plot = stability.copy()

stability_plot["Label"] = (
    stability_plot["Selection_Type"]
    + ": "
    + stability_plot["Features"]
)

fig, ax = plt.subplots(figsize=(11, 6))

ax.barh(
    stability_plot["Label"],
    stability_plot["Selection_Percentage"],
    color="#3268A2"
)

ax.set_xlim(0, 100)

ax.set_xlabel("Secilme Orani (%)")

ax.set_title(
    "Bes Dis Katta Ozellik Secimi Kararliligi"
)

fig.tight_layout()

fig.savefig(
    FIGURES / "08_feature_stability.png"
)

plt.close(fig)


# Dis kat model karsilastirmasi

plot_summary = summary.sort_values(
    "RMSE",
    ascending=False
)

fig, ax = plt.subplots(figsize=(10, 6))

ax.barh(
    plot_summary["Model"],
    plot_summary["RMSE"],
    color="#3268A2"
)

ax.set_xlabel("Dis CV RMSE (s)")
ax.set_title("Referans Modellerin Karsilastirilmasi")
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIGURES / "09_nested_cv_comparison.png"
)

plt.close(fig)


# ==========================================
# 16. SON KONTROLLER
# ==========================================

section("DENEYSEL GUVENILIRLIK KONTROLLERI")

evaluation_rows = outer_split_df.loc[
    outer_split_df["Split"] == "Evaluation"
]

assert len(evaluation_rows) == 402

assert evaluation_rows[
    "Row_Index"
].nunique() == 402

print("Dis kat sayisi: 5")
print("Ic kat sayisi: 3")
print("Benzersiz x4 grubu: 199")

print(
    "Toplam aday model egitimi:",
    5 * 3 * 29
)

print("Dis kat grup cakismasi: YOK")
print("Ic kat grup cakismasi: YOK")
print("Turetilmis giris cakismasi: YOK")
print("Her ornek dis katta bir kez kullanildi.")
print("Dis katlar ozellik seciminde kullanilmadi.")

print(
    "\nNot: Bu degerlendirme daha once"
    " incelenmis ayni veri seti uzerindedir."
)

print(
    "Tamamen bagimsiz dis veri testi degildir."
)

print("\nHenuz Mamdani modeli olusturulmadi.")
print("Tablolar:", RESULTS)
print("Grafikler:", FIGURES)

section("ASAMA 2 TAMAMLANDI")
