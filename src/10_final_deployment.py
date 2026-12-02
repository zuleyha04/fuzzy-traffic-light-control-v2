
"""
ASAMA 10 - NIHAI MAMDANI SISTEMI

2 giris, 1 cikis
5 x 3 giris kumesi
5 cikis kumesi
15 kural

1 sol omuz + 3 ucgen + 1 sag omuz

Mamdani Min-Max
Centroid durulastirma
8-25 saniye cikis sinirlandirmasi
"""

from pathlib import Path
from importlib import import_module

import argparse
import json
import hashlib
import numpy as np


# ==========================================
# 1. PROJE AYARLARI
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

OUT = ROOT / "results" / "final_model_D"
FIG = ROOT / "figures" / "final_model_D"

CONFIG = OUT / "model.json"

LABELS = [
    "Cok Kisa",
    "Kisa",
    "Orta",
    "Uzun",
    "Cok Uzun"
]

EXPECTED = [
    [0, 0, 0],
    [0, 0, 1],
    [0, 1, 2],
    [1, 2, 3],
    [3, 3, 4]
]


# ==========================================
# 2. CIKIS HESAPLAMA EVRENI
# ==========================================

def grid(c):

    lo, hi = c["output_universe"]

    return np.linspace(
        lo,
        hi,
        round((hi - lo) / c["step"]) + 1
    )


# ==========================================
# 3. CIKIS UYELIK FONKSIYONLARI
# ==========================================

def memberships(c):

    z = grid(c)

    cols = []

    for item in c["output_sets"]:

        p = item["parameters"]

        # Sol omuz: Cok Kisa

        if item["type"] == "left_shoulder":

            v = (
                (p[3] - z)
                / (p[3] - p[2])
            )

        # Sag omuz: Cok Uzun

        elif item["type"] == "right_shoulder":

            v = (
                (z - p[0])
                / (p[1] - p[0])
            )

        # Ucgen: Kisa, Orta, Uzun

        else:

            a, b, d = p

            v = np.minimum(
                (z - a) / (b - a),
                (d - z) / (d - b)
            )

        cols.append(
            np.clip(v, 0, 1)
        )

    return np.column_stack(cols)


# ==========================================
# 4. GIRIS UYELIK FONKSIYONLARI
# ==========================================

def input_mu(values, centers):

    values = np.asarray(
        values,
        dtype=float
    ).ravel()

    centers = np.asarray(
        centers,
        dtype=float
    )

    return np.column_stack([

        np.interp(
            values,
            centers,
            row
        )

        for row in np.eye(len(centers))
    ])


# ==========================================
# 5. MAMDANI MIN-MAX CENTROID
# ==========================================

def infer(c, own, other, details=False):

    own, other = np.broadcast_arrays(

        np.asarray(own, dtype=float),

        np.asarray(other, dtype=float)
    )

    own = own.ravel()
    other = other.ravel()

    # Giris dogrulamasi

    if (
        not np.isfinite(own).all()
        or not np.isfinite(other).all()
    ):

        raise ValueError(
            "Girisler sonlu olmali."
        )

    for v, centers in [

        (own, c["own_centers"]),

        (other, c["other_centers"])
    ]:

        if (
            np.any(v < centers[0])
            or np.any(v > centers[-1])
        ):

            raise ValueError(
                "Giris model araligi disinda."
            )

    if details and len(own) != 1:

        raise ValueError(
            "Ayrintili hesap tek giris cifti icindir."
        )

    z = grid(c)

    mf = memberships(c)

    matrix = np.asarray(
        c["rule_matrix"]
    )

    # BULANIKLASTIRMA

    m1 = input_mu(
        own,
        c["own_centers"]
    )

    m2 = input_mu(
        other,
        c["other_centers"]
    )

    raws = []
    finals = []

    detail = None

    # Bellek kullanimini sinirlamak
    # icin 128'li gruplar halinde hesapla.

    for start in range(
        0,
        len(own),
        128
    ):

        stop = min(
            start + 128,
            len(own)
        )

        a = m1[start:stop]

        b = m2[start:stop]

        # MIN - Kural atesleme dereceleri

        firing = np.minimum(

            a[:, :, None],

            b[:, None, :]
        )

        heights = np.zeros(
            (len(a), 5)
        )

        # Ayni cikis kumesine ait
        # kurallarin MAX birlestirmesi.

        for i, j in np.ndindex(
            matrix.shape
        ):

            k = matrix[i, j]

            heights[:, k] = np.maximum(

                heights[:, k],

                firing[:, i, j]
            )

        # MIN kirpma ve MAX birlestirme

        agg = np.maximum.reduce([

            np.minimum(

                heights[:, k, None],

                mf[None, :, k]
            )

            for k in range(5)
        ])

        # CENTROID DURULASTIRMA

        area = np.trapezoid(

            agg,

            z,

            axis=1
        )

        moment = np.trapezoid(

            agg * z,

            z,

            axis=1
        )

        assert np.all(area > 0)

        raw = moment / area

        # CIKIS SINIRLANDIRMASI

        final = np.clip(

            raw,

            *c["limits"]
        )

        raws.extend(raw)

        finals.extend(final)

        if details:

            detail = {

                "raw": float(raw[0]),

                "final": float(final[0]),

                "area": float(area[0]),

                "moment": float(moment[0]),

                "own_mu": m1[0],

                "other_mu": m2[0],

                "firing": firing[0],

                "aggregated": agg[0]
            }

    if details:

        return detail

    return (

        np.asarray(raws),

        np.asarray(finals)
    )


# ==========================================
# 6. NIHAI MODEL PARAMETRELERI
# ==========================================

def make_config(model):

    return {

        "model_id":
            "D_BothShoulders_Clipped",

        "method":
            "Mamdani Min-Max / Centroid / Saturation",

        "own_centers":
            model["Own_Centers"].tolist(),

        "other_centers":
            model["Other_Centers"].tolist(),

        "own_labels":
            list(model["Own_Labels"]),

        "other_labels":
            list(model["Other_Labels"]),

        "rule_matrix":
            model["Rule_Matrix"].tolist(),

        "output_universe": [3, 30],

        "step": 0.02,

        "limits": [8, 25],

        "output_sets": [

            {
                "label": "Cok Kisa",
                "type": "left_shoulder",
                "parameters": [3, 3, 8, 13]
            },

            {
                "label": "Kisa",
                "type": "triangle",
                "parameters": [6, 11, 16]
            },

            {
                "label": "Orta",
                "type": "triangle",
                "parameters": [9, 14, 19]
            },

            {
                "label": "Uzun",
                "type": "triangle",
                "parameters": [13, 18, 23]
            },

            {
                "label": "Cok Uzun",
                "type": "right_shoulder",
                "parameters": [18, 23, 30, 30]
            }
        ],

        "training_samples": 402,

        "rule_policy": (
            "Original triangle-based training rules "
            "retained; output shapes changed afterward"
        ),

        "evaluation": (
            "Exploratory five-fold grouped CV; "
            "no independent external test"
        ),

        "limits_basis": (
            "Observed dataset range, "
            "not verified physical limits"
        ),

        "dataset_sha256":

            hashlib.sha256(

                (
                    ROOT
                    / "data"
                    / "VehicleArrivals.csv"
                ).read_bytes()

            ).hexdigest()
    }


# ==========================================
# 7. SCIKIT-FUZZY DOGRULAMASI
# ==========================================

def validate_reference(c, detail):

    import skfuzzy as fuzz

    z = grid(c)

    ref = fuzz.defuzz(

        z,

        detail["aggregated"],

        "centroid"
    )

    assert abs(

        ref - detail["raw"]

    ) < 1e-3

    return float(ref)


# ==========================================
# 8. NIHAI MODELI OLUSTUR
# ==========================================

def build():

    import pandas as pd
    import matplotlib.pyplot as plt

    from sklearn.metrics import (
        r2_score,
        mean_absolute_error,
        mean_squared_error
    )

    exp = import_module(
        "09_fixed_rules_experiment"
    )

    rg = import_module(
        "04_rule_generation"
    )

    print("=" * 75)
    print("NIHAI MODEL D")
    print("=" * 75)

    df = rg.load_data()

    assert len(df) == 402

    # Tum veriyle nihai model kurulumu

    model = exp.build_models(df)[
        "D_BothShoulders_Clipped"
    ]

    c = make_config(model)

    assert c["rule_matrix"] == EXPECTED

    print("Veri sayisi: 402")
    print("Giris sayisi: 2")
    print("Cikis sayisi: 1")
    print("Giris kumeleri: 5 x 3")
    print("Cikis kumeleri: 5")
    print("Toplam uyelik fonksiyonu: 13")
    print("Kural sayisi: 15")

    # Deneydeki ve nihai sistemdeki
    # uyelik fonksiyonlari ayni olmali.

    assert np.allclose(

        memberships(c),

        model["Output_Design"]["Memberships"],

        atol=1e-10,

        rtol=0
    )

    print(
        "Uyelik fonksiyonu dogrulamasi: BASARILI"
    )

    raw, pred = infer(

        c,

        df["x4"],

        df["Other_Traffic"]
    )

    er, ep = exp.predict_df(
        model,
        df
    )

    assert np.allclose(
        raw,
        er,
        atol=1e-9,
        rtol=0
    )

    assert np.allclose(
        pred,
        ep,
        atol=1e-9,
        rtol=0
    )

    print(
        "Deney modeli ile nihai sistem uyumu: BASARILI"
    )

    # ======================================
    # 9. DIS CV TAHMINLERINI YENIDEN URET
    # ======================================

    splits = pd.read_csv(

        ROOT / "results"
        / "10_outer_splits.csv"
    )

    records = []

    for fold in range(1, 6):

        s = splits.loc[
            splits["Outer_Fold"] == fold
        ]

        tr = s.loc[

            s["Split"] == "Development",

            "Row_Index"

        ].to_numpy(dtype=int)

        te = s.loc[

            s["Split"] == "Evaluation",

            "Row_Index"

        ].to_numpy(dtype=int)

        assert set(

            df.iloc[tr]["x4"]

        ).isdisjoint(

            set(df.iloc[te]["x4"])
        )

        fm = exp.build_models(

            df.iloc[tr]

        )["D_BothShoulders_Clipped"]

        fc = make_config(fm)

        rr, pp = infer(

            fc,

            df.iloc[te]["x4"],

            df.iloc[te]["Other_Traffic"]
        )

        for i, r, p in zip(
            te,
            rr,
            pp
        ):

            records.append({

                "Outer_Fold": fold,

                "Row_Index": int(i),

                "Actual":
                    float(df.iloc[i]["y4"]),

                "Raw_Centroid": float(r),

                "Predicted": float(p)
            })

        print(
            f"Dis kat {fold}: BASARILI"
        )

    oof = pd.DataFrame(

        records

    ).sort_values("Row_Index")

    assert np.array_equal(

        oof["Row_Index"],

        np.arange(len(df))
    )

    previous = pd.read_csv(

        ROOT / "results"
        / "final_output_experiment"
        / "76_oof_predictions.csv"
    )

    previous = previous.loc[

        previous["Design"]
        == "D_BothShoulders_Clipped"

    ].sort_values("Row_Index")

    assert np.array_equal(

        previous["Row_Index"],

        oof["Row_Index"]
    )

    for col in [

        "Actual",

        "Raw_Centroid",

        "Predicted"
    ]:

        assert np.allclose(

            previous[col],

            oof[col],

            atol=1e-9,

            rtol=0
        )

    print(
        "402 dis CV tahmini birebir dogrulandi."
    )

    # ======================================
    # 10. PERFORMANS HESAPLAMASI
    # ======================================

    metrics = {

        "R2": r2_score(

            oof["Actual"],

            oof["Predicted"]
        ),

        "MAE": mean_absolute_error(

            oof["Actual"],

            oof["Predicted"]
        ),

        "RMSE": np.sqrt(

            mean_squared_error(

                oof["Actual"],

                oof["Predicted"]
            )
        ),

        "Clipped_Samples": int(

            (

                abs(

                    oof["Raw_Centroid"]

                    - oof["Predicted"]
                ) > 1e-6

            ).sum()
        )
    }

    # ======================================
    # 11. KONTROL YUZEYI DENETIMI
    # ======================================

    x = np.unique(np.r_[

        np.linspace(0, 360, 101),

        c["own_centers"]
    ])

    y = np.unique(np.r_[

        np.linspace(0, 700, 101),

        c["other_centers"]
    ])

    X, Y = np.meshgrid(x, y)

    r, p = infer(c, X, Y)

    Z = p.reshape(X.shape)

    dx = np.diff(Z, axis=1)

    dy = np.diff(Z, axis=0)

    audit = {

        "Grid_Points": Z.size,

        "Raw_Minimum": r.min(),

        "Raw_Maximum": r.max(),

        "Minimum": p.min(),

        "Maximum": p.max(),

        "NaN_Count":
            int(np.isnan(p).sum()),

        "Clipped_Grid_Points":
            int((abs(r - p) > 1e-6).sum()),

        "Own_Decreasing_Percent":
            100 * (dx < -1e-6).mean(),

        "Other_Decreasing_Percent":
            100 * (dy < -1e-6).mean(),

        "Own_Max_Decrease":
            max(0.0, -dx.min()),

        "Other_Max_Decrease":
            max(0.0, -dy.min())
    }

    assert np.isfinite(p).all()

    assert np.all(

        (p >= 8) & (p <= 25)
    )

    print(
        "Kontrol yuzeyi denetimi: BASARILI"
    )

    print(
        "8-25 saniye cikis siniri: BASARILI"
    )

    # ======================================
    # 12. MATEMATIKSEL ORNEKLER
    # ======================================

    cases = []

    scenarios = [

        (0, 0),

        (230, 500),

        (351, 666),

        (360, 700)
    ]

    scenarios += [

        (a, b)

        for a in c["own_centers"]

        for b in c["other_centers"]
    ]

    for a, b in scenarios:

        d = infer(

            c,

            a,

            b,

            details=True
        )

        ref = validate_reference(
            c,
            d
        )

        cases.append({

            "x4": a,

            "Other": b,

            "Area": d["area"],

            "Moment": d["moment"],

            "Raw_Centroid": d["raw"],

            "Final": d["final"],

            "Scikit_Fuzzy": ref
        })

    print(
        "Scikit-fuzzy centroid dogrulamasi: BASARILI"
    )

    # ======================================
    # 13. NIHAI MODELI JSON OLARAK KAYDET
    # ======================================

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    FIG.mkdir(
        parents=True,
        exist_ok=True
    )

    CONFIG.write_text(

        json.dumps(

            c,

            indent=2,

            ensure_ascii=False,

            allow_nan=False
        ),

        encoding="utf-8"
    )

    # Kayit ve yukleme testi

    loaded = json.loads(

        CONFIG.read_text(
            encoding="utf-8"
        )
    )

    assert np.allclose(

        infer(

            loaded,

            df["x4"],

            df["Other_Traffic"]

        )[1],

        pred,

        atol=1e-10,

        rtol=0
    )

    print(
        "JSON kayit-yukleme: BASARILI"
    )

    # ======================================
    # 14. SONUC TABLOLARINI KAYDET
    # ======================================

    tables = [

        (
            "rules",
            model["Rules"]
        ),

        (
            "oof_predictions",
            oof
        ),

        (
            "performance",
            pd.DataFrame([metrics])
        ),

        (
            "surface_audit",
            pd.DataFrame([audit])
        ),

        (
            "example_calculations",
            pd.DataFrame(cases)
        ),

        (

            "control_surface",

            pd.DataFrame({

                "x4": X.ravel(),

                "Other": Y.ravel(),

                "Raw": r,

                "Final": p
            })
        )
    ]

    for name, table in tables:

        table.to_csv(

            OUT / f"{name}.csv",

            index=False,

            encoding="utf-8-sig"
        )

    # Grafik kaydetme fonksiyonu

    def save(fig, name):

        fig.tight_layout()

        fig.savefig(

            FIG / f"{name}.png",

            dpi=300,

            bbox_inches="tight"
        )

        plt.close(fig)

    # ======================================
    # 15. GIRIS UYELIK FONKSIYONLARI
    # ======================================

    for key, title in [

        ("own", "Ilgili serit"),

        ("other", "Diger seritler")
    ]:

        v = np.linspace(

            0,

            c[key + "_centers"][-1],

            1001
        )

        fig, ax = plt.subplots(
            figsize=(9, 4)
        )

        ax.plot(

            v,

            input_mu(

                v,

                c[key + "_centers"]
            )
        )

        ax.legend(
            c[key + "_labels"]
        )

        ax.set(

            xlabel="Arac/saat",

            ylabel="Uyelik",

            title=title
        )

        save(

            fig,

            key + "_memberships"
        )

    # ======================================
    # 16. NIHAI CIKIS UYELIK FONKSIYONLARI
    # ======================================

    z = grid(c)

    mf = memberships(c)

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.plot(z, mf)

    ax.legend(LABELS)

    ax.set(

        xlabel="Saniye",

        ylabel="Uyelik",

        title="Model D - Cikis uyelikleri"
    )

    save(
        fig,
        "output_memberships"
    )

    # ======================================
    # 17. NIHAI KURAL MATRISI
    # ======================================

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    im = ax.imshow(

        c["rule_matrix"],

        vmin=0,

        vmax=4,

        cmap="viridis"
    )

    ax.set_xticks(

        range(3),

        c["other_labels"]
    )

    ax.set_yticks(

        range(5),

        c["own_labels"]
    )

    for i, j in np.ndindex((5, 3)):

        k = c["rule_matrix"][i][j]

        ax.text(

            j,

            i,

            f"K{i * 3 + j + 1}\n{LABELS[k]}",

            ha="center",

            va="center",

            color="white" if k < 3 else "black"
        )

    save(
        fig,
        "rule_matrix"
    )

    # ======================================
    # 18. 3B KONTROL YUZEYI
    # ======================================

    fig = plt.figure(
        figsize=(10, 7)
    )

    ax = fig.add_subplot(

        111,

        projection="3d"
    )

    im = ax.plot_surface(

        X,

        Y,

        Z,

        cmap="viridis",

        vmin=8,

        vmax=25
    )

    ax.set(

        xlabel="x4",

        ylabel="Other",

        zlabel="Saniye",

        title="Nihai kontrol yuzeyi"
    )

    fig.colorbar(

        im,

        ax=ax,

        shrink=0.6
    )

    save(
        fig,
        "control_surface"
    )

    # ======================================
    # 19. KONTUR GRAFIGI
    # ======================================

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    im = ax.contourf(

        X,

        Y,

        Z,

        levels=np.linspace(8, 25, 35),

        cmap="viridis",

        extend="both"
    )

    fig.colorbar(

        im,

        ax=ax,

        label="Saniye"
    )

    ax.set(

        xlabel="x4",

        ylabel="Other",

        title="Nihai kontur"
    )

    save(
        fig,
        "contour"
    )

    # ======================================
    # 20. CENTROID DURULASTIRMA GRAFIKLERI
    # ======================================

    for a, b in [

        (0, 0),

        (230, 500),

        (360, 700)
    ]:

        d = infer(

            c,

            a,

            b,

            details=True
        )

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        ax.plot(

            z,

            mf,

            "--",

            alpha=0.5
        )

        ax.fill_between(

            z,

            d["aggregated"],

            alpha=0.3
        )

        ax.axvline(

            d["raw"],

            color="red",

            label=f'Centroid {d["raw"]:.4f}'
        )

        ax.axvline(

            d["final"],

            color="black",

            linestyle=":",

            label=f'Nihai {d["final"]:.4f}'
        )

        ax.legend()

        ax.set(

            xlabel="Saniye",

            ylabel="Uyelik",

            title=f"x4={a}, Other={b}"
        )

        save(

            fig,

            f"centroid_{a}_{b}"
        )

    # ======================================
    # 21. REFERANS VE TAHMIN GRAFIGI
    # ======================================

    fig, ax = plt.subplots(
        figsize=(6, 6)
    )

    ax.scatter(

        oof["Actual"],

        oof["Predicted"],

        alpha=0.5
    )

    ax.plot(

        [8, 25],

        [8, 25],

        "k--"
    )

    ax.set(

        xlabel="Referans",

        ylabel="Tahmin",

        title="Kesifsel dis CV"
    )

    save(

        fig,

        "actual_vs_predicted"
    )

    # ======================================
    # 22. NIHAI SONUCLAR
    # ======================================

    print("\n" + "=" * 75)
    print("NIHAI PERFORMANS")
    print("=" * 75)

    for key, value in metrics.items():

        print(key, ":", value)

    print("\n" + "=" * 75)
    print("KONTROL YUZEYI DENETIMI")
    print("=" * 75)

    for key, value in audit.items():

        print(key, ":", value)

    print("\n" + "=" * 75)
    print("NIHAI ORNEK HESAPLAMALAR")
    print("=" * 75)

    print(

        pd.DataFrame(cases)

        .round(6)

        .to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("NIHAI MODEL D KAYDEDILDI")
    print("=" * 75)

    print("Model:", CONFIG)

    print("Tablolar:", OUT)

    print("Grafikler:", FIG)

    print(
        "402 dis CV tahmini birebir dogrulandi."
    )

    print(
        "JSON ve scikit-fuzzy kontrolleri basarili."
    )

    print(
        "8-25 saniye veri setine dayali "
        "uygulama siniridir."
    )

    print(
        "Bagimsiz harici veri testi yapilmamistir."
    )

    print("\nPROJE TAMAMLANDI")


# ==========================================
# 23. TERMINAL UZERINDEN TAHMIN
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--predict",

        nargs=2,

        type=float,

        metavar=("OWN", "OTHER")
    )

    args = parser.parse_args()

    # Parametre verilmediyse modeli kur.

    if args.predict is None:

        build()

        return

    # Kaydedilen modeli yukle.

    c = json.loads(

        CONFIG.read_text(
            encoding="utf-8"
        )
    )

    d = infer(

        c,

        *args.predict,

        details=True
    )

    print("\n" + "=" * 75)
    print("MAMDANI TAHMINI")
    print("=" * 75)

    print("x4:", args.predict[0])

    print("Other:", args.predict[1])

    print(
        "\nBirinci giris uyelik dereceleri:"
    )

    for label, value in zip(

        c["own_labels"],

        d["own_mu"]
    ):

        print(

            f"{label}: {value:.6f}"
        )

    print(
        "\nIkinci giris uyelik dereceleri:"
    )

    for label, value in zip(

        c["other_labels"],

        d["other_mu"]
    ):

        print(

            f"{label}: {value:.6f}"
        )

    print("\nAKTIF KURALLAR")

    for i, j in np.ndindex((5, 3)):

        if d["firing"][i, j] > 0:

            k = c["rule_matrix"][i][j]

            print(

                f"K{i * 3 + j + 1}: "

                f"{LABELS[k]} | "

                f"MIN={d['firing'][i, j]:.6f}"
            )

    print("\nBirlesik alan:", d["area"])

    print("Birinci moment:", d["moment"])

    print(

        f"Ham Centroid: "

        f"{d['raw']:.6f} saniye"
    )

    print(

        f"Nihai cikis: "

        f"{d['final']:.6f} saniye"
    )

    if abs(

        d["raw"] - d["final"]

    ) > 1e-6:

        print(
            "Cikis sinirlandirmasi uygulandi."
        )


if __name__ == "__main__":

    main()
