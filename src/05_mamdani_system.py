
"""
ASAMA 5
Mamdani Min-Max Bulanik Cikarim Sistemi

- Bulaniklastirma
- AND = MIN
- Implication = MIN
- Aggregation = MAX
- Defuzzification = Centroid
- Matematiksel dogruluk testleri

Henuz dis degerlendirme yapilmaz.
"""

from pathlib import Path
from importlib import import_module

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

mf = import_module("03_membership_functions")
rg = import_module("04_rule_generation")

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "inference"
FIGURES = ROOT / "figures" / "inference"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams["savefig.dpi"] = 300

GRID = mf.OUTPUT_GRID


# ==========================================
# 1. TEK ORNEK ICIN MAMDANI CIKARIMI
# ==========================================

def predict_one(model, own, other=0, details=False):

    own = float(own)
    other = float(other)

    if not np.isfinite([own, other]).all():
        raise ValueError("Girisler sonlu olmali.")

    if own < 0 or other < 0:
        raise ValueError("Arac sayisi negatif olamaz.")

    own_mu = mf.input_memberships(
        [own],
        model["Own_Centers"]
    )[0]

    if model["Other_Centers"] is None:

        other_mu = np.array([1.0])

    else:

        other_mu = mf.input_memberships(
            [other],
            model["Other_Centers"]
        )[0]

    output_mfs = model[
        "Output_Design"
    ]["Memberships"]

    matrix = model["Rule_Matrix"]

    aggregated = np.zeros_like(GRID)

    active_rules = []

    # Tum kurallari degerlendir.

    for i in range(len(own_mu)):

        for j in range(len(other_mu)):

            # AND = MIN

            alpha = min(
                own_mu[i],
                other_mu[j]
            )

            if alpha <= 0:
                continue

            output_index = matrix[i, j]

            # Implication = MIN

            clipped = np.minimum(
                alpha,
                output_mfs[:, output_index]
            )

            # Aggregation = MAX

            aggregated = np.maximum(
                aggregated,
                clipped
            )

            active_rules.append({

                "Rule_ID":
                    i * len(other_mu) + j + 1,

                "Input1_Set":
                    model["Own_Labels"][i],

                "Input2_Set":
                    model["Other_Labels"][j],

                "Output_Set":
                    model["Output_Design"][
                        "Labels"
                    ][output_index],

                "Own_Membership": own_mu[i],

                "Other_Membership": other_mu[j],

                "Firing_Strength": alpha,

                "Output_Index": output_index,

                "Clipped_Membership": clipped
            })

    # Bulanik alanin hesaplanmasi.

    area = float(
        np.trapezoid(
            aggregated,
            GRID
        )
    )

    if area <= 1e-12:

        raise ValueError(
            "Bulanik cikis alani sifir."
        )

    # Birinci moment.

    moment = float(
        np.trapezoid(
            GRID * aggregated,
            GRID
        )
    )

    # Centroid durulastirma.

    prediction = moment / area

    # Sayisal aralik kontrolu.

    assert (
        mf.OUTPUT_MIN - 1e-6
        <= prediction
        <= mf.OUTPUT_MAX + 1e-6
    )

    assert np.all(aggregated >= 0)

    assert np.all(aggregated <= 1)

    maximum_active = (
        2 if model["Other_Centers"] is None
        else 4
    )

    assert (
        1 <= len(active_rules)
        <= maximum_active
    )

    if details:

        return {
            "Prediction": prediction,

            "Own_Memberships": own_mu,

            "Other_Memberships": other_mu,

            "Active_Rules": active_rules,

            "Aggregated": aggregated,

            "Area": area,

            "Moment": moment
        }

    return prediction


# ==========================================
# 2. HIZLI TOPLU TAHMIN
# ==========================================

def predict_batch(
    model,
    own_values,
    other_values=None,
    batch_size=128
):

    own_values = np.asarray(
        own_values,
        dtype=float
    ).reshape(-1)

    if other_values is None:

        other_values = np.zeros(
            len(own_values)
        )

    other_values = np.asarray(
        other_values,
        dtype=float
    ).reshape(-1)

    assert len(own_values) == len(other_values)

    assert np.isfinite(own_values).all()

    assert np.isfinite(other_values).all()

    assert np.all(own_values >= 0)

    assert np.all(other_values >= 0)

    assert batch_size > 0

    own_mu = mf.input_memberships(
        own_values,
        model["Own_Centers"]
    )

    if model["Other_Centers"] is None:

        other_mu = np.ones(
            (len(own_values), 1)
        )

    else:

        other_mu = mf.input_memberships(
            other_values,
            model["Other_Centers"]
        )

    matrix = model["Rule_Matrix"]

    output_mfs = model[
        "Output_Design"
    ]["Memberships"]

    predictions = []

    # Bellek kullanimini sinirlamak icin
    # kucuk gruplar halinde tahmin.

    for start in range(
        0, len(own_values), batch_size
    ):

        stop = min(
            start + batch_size,
            len(own_values)
        )

        own_part = own_mu[start:stop]

        other_part = other_mu[start:stop]

        heights = np.zeros((
            stop - start,
            output_mfs.shape[1]
        ))

        # Ayni cikis kumesine sahip
        # kurallarin maksimum ateslemesi.

        for i in range(matrix.shape[0]):

            for j in range(matrix.shape[1]):

                alpha = np.minimum(
                    own_part[:, i],
                    other_part[:, j]
                )

                k = matrix[i, j]

                heights[:, k] = np.maximum(
                    heights[:, k],
                    alpha
                )

        # MIN implication ve MAX aggregation.

        aggregated = np.zeros((
            stop - start,
            len(GRID)
        ))

        for k in range(output_mfs.shape[1]):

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

        if np.any(areas <= 1e-12):

            raise ValueError(
                "Toplu tahminde bos cikis."
            )

        moments = np.trapezoid(
            aggregated * GRID[None, :],
            GRID,
            axis=1
        )

        batch_predictions = (
            moments / areas
        )

        predictions.extend(
            batch_predictions
        )

    predictions = np.asarray(
        predictions
    )

    assert np.isfinite(predictions).all()

    assert np.all(
        predictions >= mf.OUTPUT_MIN - 1e-6
    )

    assert np.all(
        predictions <= mf.OUTPUT_MAX + 1e-6
    )

    return predictions


# ==========================================
# 3. DATAFRAME UZERINDE TAHMIN
# ==========================================

def predict_dataframe(model, data):

    return predict_batch(

        model,

        data["x4"].to_numpy(),

        data["Other_Traffic"].to_numpy()
    )


# ==========================================
# 4. BAGIMSIZ SCikit-FUZZY DOGRULAMASI
# ==========================================

def reference_prediction(model, own, other):

    import skfuzzy as fuzz

    own_mu = mf.input_memberships(
        [own],
        model["Own_Centers"]
    )[0]

    if model["Other_Centers"] is None:

        other_mu = np.array([1.0])

    else:

        other_mu = mf.input_memberships(
            [other],
            model["Other_Centers"]
        )[0]

    matrix = model["Rule_Matrix"]

    # Cikis uyelikleri scikit-fuzzy
    # fonksiyonuyla yeniden olusturulur.

    output_mfs = [

        fuzz.trimf(GRID, params)

        for params in model[
            "Output_Design"
        ]["Parameters"]
    ]

    clipped_outputs = []

    for i in range(matrix.shape[0]):

        for j in range(matrix.shape[1]):

            alpha = np.fmin(
                own_mu[i],
                other_mu[j]
            )

            clipped_outputs.append(

                np.fmin(
                    alpha,
                    output_mfs[matrix[i, j]]
                )
            )

    aggregated = np.maximum.reduce(
        clipped_outputs
    )

    return float(
        fuzz.defuzz(
            GRID,
            aggregated,
            "centroid"
        )
    )


# ==========================================
# 5. KONTROL YUZEYI
# ==========================================

def control_surface(model, grid_size=61):

    own_grid = np.unique(
        np.concatenate([

            np.linspace(
                0, 360, grid_size
            ),

            model["Own_Centers"]
        ])
    )

    if model["Other_Centers"] is None:

        other_grid = np.array([0.0])

    else:

        other_grid = np.unique(
            np.concatenate([

                np.linspace(
                    0, 700, grid_size
                ),

                model["Other_Centers"]
            ])
        )

    X, Y = np.meshgrid(
        own_grid,
        other_grid
    )

    Z = predict_batch(
        model,
        X.ravel(),
        Y.ravel()
    ).reshape(X.shape)

    assert np.isfinite(Z).all()

    own_diff = np.diff(
        Z, axis=1
    )

    other_diff = np.diff(
        Z, axis=0
    )

    # Sayisal yuvarlama hatalarini
    # monotonluk ihlali saymiyoruz.

    tolerance = 1e-6

    own_violations = int(
        (own_diff < -tolerance).sum()
    )

    other_violations = int(
        (other_diff < -tolerance).sum()
    )

    audit = {

        "Grid_Points": Z.size,

        "NaN_Count": int(
            np.isnan(Z).sum()
        ),

        "Minimum_Output": Z.min(),

        "Maximum_Output": Z.max(),

        "Own_Decreasing_Steps":
            own_violations,

        "Own_Decreasing_Percentage":
            100 * own_violations
            / own_diff.size,

        "Own_Max_Decrease":
            max(0.0, -own_diff.min()),

        "Other_Decreasing_Steps":
            other_violations,

        "Other_Decreasing_Percentage":
            100 * other_violations
            / other_diff.size
            if other_diff.size else 0.0,

        "Other_Max_Decrease":
            max(0.0, -other_diff.min())
            if other_diff.size else 0.0
    }

    return X, Y, Z, audit


# ==========================================
# 6. ORNEK DURULASTIRMA GRAFIGI
# ==========================================

def plot_example(model, own, other):

    detail = predict_one(
        model,
        own,
        other,
        details=True
    )

    output_mfs = model[
        "Output_Design"
    ]["Memberships"]

    labels = model[
        "Output_Design"
    ]["Labels"]

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    for k, label in enumerate(labels):

        ax.plot(
            GRID,
            output_mfs[:, k],
            linestyle="--",
            alpha=0.6,
            label=label
        )

    ax.fill_between(

        GRID,

        detail["Aggregated"],

        alpha=0.35,

        color="#3268A2",

        label="Birlesik bulanik cikis"
    )

    prediction = detail["Prediction"]

    ax.axvline(

        prediction,

        color="red",

        linestyle="--",

        linewidth=2,

        label=f"Centroid = {prediction:.4f} s"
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

    fig.tight_layout()

    fig.savefig(
        FIGURES / "01_example_defuzzification.png"
    )

    plt.close(fig)


# ==========================================
# 7. ANA DENETIM PROGRAMI
# ==========================================

def main():

    df = rg.load_data()

    splits = pd.read_csv(
        ROOT / "results"
        / "11_inner_splits.csv"
    )

    indices = splits.loc[

        (splits["Outer_Fold"] == 1)

        & (splits["Inner_Fold"] == 1)

        & (splits["Split"] == "Training"),

        "Row_Index"

    ].to_numpy(dtype=int)

    train = df.iloc[indices].copy()

    candidates = mf.candidate_models()

    print("=" * 75)
    print("MAMDANI CIKARIM MOTORU DENETIMI")
    print("=" * 75)

    print("Egitim ornegi:", len(train))

    print("Aday model:", len(candidates))

    # --------------------------------------
    # TEST 1
    # Tekli, toplu ve referans tahmin
    # sonuclarinin karsilastirilmasi.
    # --------------------------------------

    rng = np.random.default_rng(42)

    checks = []

    for candidate in candidates:

        model = rg.generate_rules(
            train,
            candidate
        )

        # Sinir degerleri ve rastgele
        # test noktalari.

        own_test = np.r_[

            [0, 150, 200, 230, 260, 360],

            rng.uniform(0, 360, 20)
        ]

        other_test = np.r_[

            [0, 430, 500, 600, 700, 700],

            rng.uniform(0, 700, 20)
        ]

        scalar = np.array([

            predict_one(model, x, o)

            for x, o in zip(
                own_test,
                other_test
            )
        ])

        batch = predict_batch(

            model,

            own_test,

            other_test
        )

        reference = np.array([

            reference_prediction(
                model, x, o
            )

            for x, o in zip(
                own_test,
                other_test
            )
        ])

        batch_difference = float(
            np.max(
                np.abs(scalar - batch)
            )
        )

        reference_difference = float(
            np.max(
                np.abs(scalar - reference)
            )
        )

        assert batch_difference < 1e-8

        # Trapez integrasyonu ile
        # scikit-fuzzy centroid arasinda
        # kucuk sayisal fark olabilir.

        assert reference_difference < 1e-3

        checks.append({

            "Model_ID":
                candidate["Model_ID"],

            "Test_Points": len(scalar),

            "Scalar_Batch_Max_Difference":
                batch_difference,

            "Reference_Max_Difference":
                reference_difference,

            "Passed": True
        })

        print(

            f"{candidate['Model_ID']:48s}"
            f" | BASARILI"
            f" | Fark="
            f"{reference_difference:.8f}"
        )

    checks_df = pd.DataFrame(checks)

    checks_df.to_csv(

        RESULTS
        / "26_inference_verification.csv",

        index=False,

        encoding="utf-8-sig"
    )

    # --------------------------------------
    # TEST 2
    # Ornek model.
    # --------------------------------------

    candidate = next(

        c for c in candidates

        if c["Model_ID"] == (
            "Double_5x3__"
            "Traffic_Aware__"
            "Symmetric_5"
        )
    )

    model = rg.generate_rules(
        train,
        candidate
    )

    print("\n" + "=" * 75)
    print("ORNEK MODEL")
    print("=" * 75)

    print(
        "Model:",
        candidate["Model_ID"]
    )

    # --------------------------------------
    # TEST 3
    # Uyelik merkezindeki tek kural testi.
    # --------------------------------------

    print("\nTEK KURAL MERKEZ TESTLERI")

    center_checks = []

    matrix = model["Rule_Matrix"]

    output_centers = model[
        "Output_Design"
    ]["Centers"]

    for i, own in enumerate(
        model["Own_Centers"]
    ):

        for j, other in enumerate(
            model["Other_Centers"]
        ):

            expected = output_centers[
                matrix[i, j]
            ]

            detail = predict_one(

                model,

                own,

                other,

                details=True
            )

            prediction = detail["Prediction"]

            assert len(
                detail["Active_Rules"]
            ) == 1

            assert np.isclose(
                prediction,
                expected,
                atol=1e-6
            )

            center_checks.append({

                "Own_Traffic": own,

                "Other_Traffic": other,

                "Expected": expected,

                "Predicted": prediction,

                "Passed": True
            })

            print(

                f"x4={own:6.1f}, "
                f"Other={other:6.1f} | "
                f"Beklenen={expected:.2f} | "
                f"Tahmin={prediction:.6f}"
            )

    pd.DataFrame(center_checks).to_csv(

        RESULTS
        / "27_rule_center_tests.csv",

        index=False,

        encoding="utf-8-sig"
    )

    # --------------------------------------
    # TEST 4
    # Ayrintili ornek hesaplama.
    # --------------------------------------

    own = 230
    other = 500

    detail = predict_one(

        model,

        own,

        other,

        details=True
    )

    print("\n" + "=" * 75)
    print("AYRINTILI MAMDANI HESABI")
    print("=" * 75)

    print("x4:", own)
    print("Other:", other)

    print("\nBIRINCI GIRIS UYELIKLERI")

    for label, value in zip(

        model["Own_Labels"],

        detail["Own_Memberships"]
    ):

        print(f"{label}: {value:.6f}")

    print("\nIKINCI GIRIS UYELIKLERI")

    for label, value in zip(

        model["Other_Labels"],

        detail["Other_Memberships"]
    ):

        print(f"{label}: {value:.6f}")

    active = pd.DataFrame([

        {

            k: v

            for k, v in rule.items()

            if k != "Clipped_Membership"
        }

        for rule in detail["Active_Rules"]
    ])

    print("\nAKTIF KURALLAR")

    print(

        active.round(6)

        .to_string(index=False)
    )

    active.to_csv(

        RESULTS
        / "28_example_active_rules.csv",

        index=False,

        encoding="utf-8-sig"
    )

    aggregated = pd.DataFrame({

        "Output_Value": GRID,

        "Aggregated_Membership":
            detail["Aggregated"]
    })

    aggregated.to_csv(

        RESULTS
        / "29_aggregated_output.csv",

        index=False,

        encoding="utf-8-sig"
    )

    example_result = pd.DataFrame([{

        "Own_Traffic": own,

        "Other_Traffic": other,

        "Area": detail["Area"],

        "Moment": detail["Moment"],

        "Centroid": detail["Prediction"],

        "Reference_Centroid":
            reference_prediction(
                model, own, other
            )
    }])

    example_result.to_csv(

        RESULTS
        / "30_example_centroid.csv",

        index=False,

        encoding="utf-8-sig"
    )

    print("\nBirlesik alan:", detail["Area"])

    print("Birinci moment:", detail["Moment"])

    print(

        "Centroid:",

        round(detail["Prediction"], 6)
    )

    plot_example(
        model,
        own,
        other
    )

    # --------------------------------------
    # TEST 5
    # Kontrol yuzeyi.
    # --------------------------------------

    X, Y, Z, audit = control_surface(
        model
    )

    pd.DataFrame([audit]).to_csv(

        RESULTS
        / "31_surface_audit.csv",

        index=False,

        encoding="utf-8-sig"
    )

    pd.DataFrame({

        "Own_Traffic": X.ravel(),

        "Other_Traffic": Y.ravel(),

        "Predicted": Z.ravel()

    }).to_csv(

        RESULTS
        / "32_control_surface.csv",

        index=False,

        encoding="utf-8-sig"
    )

    print("\n" + "=" * 75)
    print("KONTROL YUZEYI DENETIMI")
    print("=" * 75)

    for key, value in audit.items():

        print(key, ":", value)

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
        "Ornek Mamdani Kontrol Yuzeyi"
    )

    fig.colorbar(

        surface,

        ax=ax,

        shrink=0.6
    )

    fig.tight_layout()

    fig.savefig(

        FIGURES
        / "02_control_surface.png"
    )

    plt.close(fig)

    # --------------------------------------
    # SONUC
    # --------------------------------------

    print("\n" + "=" * 75)
    print("ASAMA 5 TAMAMLANDI")
    print("=" * 75)

    print(

        "Dogrulanan aday model:",

        len(checks_df)
    )

    print(

        "Tekli ve toplu tahmin: BASARILI"
    )

    print(

        "Scikit-fuzzy karsilastirmasi:"
        " BASARILI"
    )

    print(

        "Kural merkezi testleri:",

        len(center_checks),

        "/", len(center_checks)
    )

    print("Centroid hesabi: BASARILI")

    print("Cikis araligi: BASARILI")

    print("Bos cikis: YOK")

    print(

        "\nHenuz nihai model secilmedi."
    )

    print(

        "Henuz dis CV performansi"
        " hesaplanmadi."
    )

    print("\nTablolar:", RESULTS)

    print("Grafikler:", FIGURES)


if __name__ == "__main__":

    main()
