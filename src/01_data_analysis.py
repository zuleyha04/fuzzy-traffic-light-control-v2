
"""
ASAMA 1
Veri Analizi ve Bilimsel Veri Denetimi
"""

from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data" / "VehicleArrivals.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

plt.rcParams["savefig.dpi"] = 300

def section(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)

def save_table(df, name, index=False):
    df.to_csv(
        RESULTS / name,
        index=index,
        encoding="utf-8-sig"
    )

def save_plot(name):
    plt.tight_layout()
    plt.savefig(
        FIGURES / name,
        bbox_inches="tight"
    )
    plt.close()


# ==========================================
# 1. VERI SETINI OKU VE DOGRULA
# ==========================================

df = pd.read_csv(DATA)

original_columns = [
    "x1", "x2", "x3", "x4",
    "y1", "y2", "y3", "y4"
]

assert df.columns.tolist() == original_columns

assert df.shape == (402, 8)

assert df.isna().sum().sum() == 0

assert np.isfinite(
    df.to_numpy(dtype=float)
).all()

assert (df >= 0).all().all()

assert np.all(
    df.to_numpy() == np.floor(df.to_numpy())
)

section("VERI SETI DOGRULAMASI")

print("Dosya:", DATA.name)
print("Boyut:", df.shape)
print("Eksik deger:", df.isna().sum().sum())
print("Tekrar eden satir:", df.duplicated().sum())

print("\nVeri seti SHA256:")

print(
    hashlib.sha256(DATA.read_bytes()).hexdigest()
)

print("\nIlk 5 satir:")
print(df.head().to_string(index=False))


# ==========================================
# 2. VERI KALITESI
# ==========================================

quality = pd.DataFrame({
    "Variable": df.columns,
    "Data_Type": df.dtypes.astype(str).values,
    "Missing": df.isna().sum().values,
    "Unique": df.nunique().values,
    "Zero_Count": (df == 0).sum().values,
    "Negative_Count": (df < 0).sum().values
})

save_table(
    quality,
    "01_data_quality.csv"
)

section("VERI KALITESI")

print(quality.to_string(index=False))


# ==========================================
# 3. TANIMLAYICI ISTATISTIKLER
# ==========================================

statistics = df.describe().T

statistics["median"] = df.median()
statistics["skewness"] = df.skew()

save_table(
    statistics,
    "02_descriptive_statistics.csv",
    index=True
)

section("TANIMLAYICI ISTATISTIKLER")

print(
    statistics.round(4).to_string()
)


# ==========================================
# 4. YENI TRAFIK OZELLIKLERI
# ==========================================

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

assert df["Lane4_Share"].between(0, 1).all()

assert np.array_equal(
    df["Total_Traffic"].to_numpy(),
    df[["x1", "x2", "x3", "x4"]]
    .sum(axis=1).to_numpy()
)

features = [
    "x1", "x2", "x3", "x4",
    "Other_Traffic",
    "Total_Traffic",
    "Lane4_Share"
]

section("TURETILMIS OZELLIKLER")

print(
    df[features + ["y4"]]
    .describe().round(4).to_string()
)


# ==========================================
# 5. KORELASYON ANALIZI
# ==========================================

pearson = df.corr(method="pearson")
spearman = df.corr(method="spearman")

save_table(
    pearson,
    "03_pearson_correlation.csv",
    index=True
)

save_table(
    spearman,
    "04_spearman_correlation.csv",
    index=True
)

target_correlations = pd.DataFrame({
    "Feature": features,
    "Pearson": [
        pearson.loc[f, "y4"]
        for f in features
    ],
    "Spearman": [
        spearman.loc[f, "y4"]
        for f in features
    ]
})

save_table(
    target_correlations,
    "05_target_correlations.csv"
)

section("Y4 ILE KORELASYONLAR")

print(
    target_correlations.round(4)
    .to_string(index=False)
)


# ==========================================
# 6. TEKRAR EDEN GIRISLERIN DENETIMI
# ==========================================

original_groups = df.groupby(
    ["x1", "x2", "x3", "x4"]
).ngroups

derived_groups = df.groupby(
    ["x4", "Other_Traffic"]
).ngroups

# Tek girisli model de kullanilacagi icin
# x4 tekrarlarini ayrica inceliyoruz.

single_groups = df.groupby("x4").ngroups

section("GIRIS TEKRARLARI")

print("Toplam satir:", len(df))

print(
    "Benzersiz 4 orijinal giris:",
    original_groups
)

print(
    "Benzersiz 2 turetilmis giris:",
    derived_groups
)

print(
    "Benzersiz x4 degeri:",
    single_groups
)


# ==========================================
# 7. AYNI GIRIS FARKLI CIKIS KONTROLU
# ==========================================

def inspect_groups(columns, name):

    table = (
        df.groupby(columns)
        .agg(
            Samples=("y4", "size"),
            Unique_Outputs=("y4", "nunique"),
            Minimum_Output=("y4", "min"),
            Maximum_Output=("y4", "max"),
            Mean_Output=("y4", "mean")
        )
        .reset_index()
    )

    table["Output_Range"] = (
        table["Maximum_Output"]
        - table["Minimum_Output"]
    )

    conflicts = table.loc[
        table["Unique_Outputs"] > 1
    ].copy()

    save_table(
        table,
        f"06_groups_{name}.csv"
    )

    save_table(
        conflicts,
        f"07_conflicts_{name}.csv"
    )

    print("\nGrup tipi:", name)

    print("Toplam grup:", len(table))

    print(
        "Tekrar eden grup:",
        (table["Samples"] > 1).sum()
    )

    print(
        "Ayni giris, farkli cikis:",
        len(conflicts)
    )

    print(
        "Maksimum cikis farki:",
        table["Output_Range"].max()
    )

    return conflicts


section("AYNI GIRIS FARKLI CIKIS DENETIMI")

inspect_groups(
    ["x1", "x2", "x3", "x4"],
    "original"
)

inspect_groups(
    ["x4", "Other_Traffic"],
    "two_inputs"
)

inspect_groups(
    ["x4"],
    "single_input"
)


# ==========================================
# 8. HEDEF DEGISKEN DAGILIMI
# ==========================================

frequency = (
    df["y4"]
    .value_counts()
    .sort_index()
)

frequency_df = pd.DataFrame({
    "Green_Time": frequency.index,
    "Samples": frequency.values,
    "Percentage":
        100 * frequency.values / len(df)
})

save_table(
    frequency_df,
    "08_target_frequency.csv"
)

section("YESIL ISIK SURESI DAGILIMI")

print(
    frequency_df.round(4)
    .to_string(index=False)
)

print(
    "\nTam 8 saniyelik ornek orani:",
    round(100 * (df["y4"] == 8).mean(), 4)
)


# ==========================================
# 9. TRAFIK ARALIKLARINA GORE CIKIS
# ==========================================

# Bu araliklar kesifsel analiz icindir.
# Henuz bulanik uyelik sinirlari degildir.

df["Traffic_Interval"] = pd.cut(
    df["x4"],
    bins=[-1, 50, 100, 150, 200, 250, 360],
    labels=[
        "0-50", "51-100", "101-150",
        "151-200", "201-250", "251-360"
    ]
)

traffic_summary = (
    df.groupby(
        "Traffic_Interval",
        observed=True
    )
    .agg(
        Samples=("y4", "size"),
        Mean_Green_Time=("y4", "mean"),
        Median_Green_Time=("y4", "median"),
        Min_Green_Time=("y4", "min"),
        Max_Green_Time=("y4", "max")
    )
    .reset_index()
)

save_table(
    traffic_summary,
    "09_traffic_interval_analysis.csv"
)

section("TRAFIK ARALIKLARINA GORE YESIL SURE")

print(
    traffic_summary.round(4)
    .to_string(index=False)
)


# ==========================================
# 10. VERI DAGILIMI GRAFIKLERI
# ==========================================

df[original_columns].hist(
    bins=20,
    figsize=(13, 10),
    color="#3268A2",
    edgecolor="white"
)

plt.suptitle("Degisken Dagilimlari")

save_plot("01_variable_distributions.png")


# ==========================================
# 11. KORELASYON MATRISI
# ==========================================

plt.figure(figsize=(11, 9))

sns.heatmap(
    pearson.loc[
        original_columns,
        original_columns
    ],
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1
)

plt.title("Pearson Korelasyon Matrisi")

save_plot("02_pearson_correlation.png")


# ==========================================
# 12. HEDEF DAGILIMI GRAFIGI
# ==========================================

plt.figure(figsize=(10, 5))

plt.bar(
    frequency.index,
    frequency.values,
    color="#3268A2"
)

plt.xticks(frequency.index)

plt.xlabel("Yesil Isik Suresi (s)")
plt.ylabel("Ornek Sayisi")
plt.title("Hedef Degisken Dagilimi")

save_plot("03_target_distribution.png")


# ==========================================
# 13. X4 - Y4 ILISKISI
# ==========================================

plt.figure(figsize=(10, 6))

plt.scatter(
    df["x4"],
    df["y4"],
    alpha=0.5,
    color="#3268A2"
)

plt.xlabel("x4 - Arac/saat")
plt.ylabel("y4 - Yesil sure (s)")
plt.title("Arac Sayisi ve Yesil Sure")
plt.grid(alpha=0.2)

save_plot("04_own_traffic_vs_green_time.png")


# ==========================================
# 14. IKI GIRISIN BIRLIKTE DAGILIMI
# ==========================================

plt.figure(figsize=(10, 7))

points = plt.scatter(
    df["x4"],
    df["Other_Traffic"],
    c=df["y4"],
    cmap="viridis",
    alpha=0.8
)

plt.colorbar(
    points,
    label="Yesil sure (s)"
)

plt.xlabel("Ilgili Serit (arac/saat)")
plt.ylabel("Diger Seritler (arac/saat)")
plt.title("Iki Girisin Birlikte Dagilimi")
plt.grid(alpha=0.2)

save_plot("05_input_space.png")


# ==========================================
# 15. TRAFIK ARALIKLARI
# ==========================================

plt.figure(figsize=(10, 5))

plt.bar(
    traffic_summary[
        "Traffic_Interval"
    ].astype(str),

    traffic_summary[
        "Mean_Green_Time"
    ],

    color="#3268A2"
)

plt.xlabel("Saatlik Arac Sayisi Araligi")
plt.ylabel("Ortalama Yesil Sure (s)")
plt.title("Trafik Talebi ve Ortalama Sure")

save_plot("06_traffic_intervals.png")


# ==========================================
# 16. ISLEM SONU
# ==========================================

section("BILIMSEL VERI DENETIMI TAMAMLANDI")

print("Toplam veri:", len(df))

print("Veri temizleme: YAPILMADI")

print("Silinen ornek: 0")

print("Henuz model olusturulmadi.")

print("Henuz veri bolme yapilmadi.")

print("Tablolar:", RESULTS)
print("Grafikler:", FIGURES)
