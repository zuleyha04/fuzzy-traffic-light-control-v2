
"""
ASAMA 4
Veri Tabanli Bulanik Kural Olusturma

- Uyelik derecesiyle agirliklandirilmis cikis
- Kural destek analizi
- Desteksiz kurallarin tamamlanmasi
- Kural matrisi tutarlilik kontrolu

Dis degerlendirme verileri kullanilmaz.
"""

from pathlib import Path
from importlib import import_module
from itertools import product

import numpy as np
import pandas as pd

mf = import_module("03_membership_functions")

ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results"
RULE_RESULTS = RESULTS / "rules"

RULE_RESULTS.mkdir(
    parents=True,
    exist_ok=True
)

# Zayif destek icin operasyonel esikler.
MIN_SUPPORT = 1.0
MIN_EFFECTIVE_SAMPLES = 5.0


# ==========================================
# 1. VERI SETI
# ==========================================

def load_data():

    df = pd.read_csv(
        ROOT / "data" / "VehicleArrivals.csv"
    )

    df["Other_Traffic"] = (
        df["x1"] + df["x2"] + df["x3"]
    )

    return df


# ==========================================
# 2. KURAL DESTEK HESABI
# ==========================================

def calculate_support(weights, targets):

    weights = np.asarray(
        weights,
        dtype=float
    )

    targets = np.asarray(
        targets,
        dtype=float
    )

    support = float(weights.sum())

    active_samples = int(
        (weights > 0).sum()
    )

    if support <= 1e-12:

        return {
            "Total_Support": 0.0,
            "Active_Samples": 0,
            "Effective_Samples": 0.0,
            "Weighted_Output": np.nan,
            "Support_Status": "Unsupported"
        }

    effective_samples = (
        support ** 2
        / np.sum(weights ** 2)
    )

    weighted_output = (
        np.sum(weights * targets)
        / support
    )

    assert (
        targets.min()
        <= weighted_output + 1e-10
    )

    assert (
        weighted_output
        <= targets.max() + 1e-10
    )

    if (
        support < MIN_SUPPORT
        or effective_samples
        < MIN_EFFECTIVE_SAMPLES
    ):

        status = "Weak_Support"

    else:

        status = "Data_Supported"

    return {
        "Total_Support": support,
        "Active_Samples": active_samples,
        "Effective_Samples": effective_samples,
        "Weighted_Output": weighted_output,
        "Support_Status": status
    }


# ==========================================
# 3. EN YAKIN CIKIS KUMESI
# ==========================================

def nearest_output(value, centers):

    return int(
        np.argmin(
            np.abs(
                np.asarray(centers) - value
            )
        )
    )


# ==========================================
# 4. DESTEKLENEN KURALLARDAN TAMAMLAMA
# ==========================================

def complete_missing_rules(
    matrix,
    support_matrix,
    weighted_matrix,
    output_centers
):

    matrix = matrix.copy()

    # Gercek veri destegi bulunan kurallar.
    known = np.argwhere(matrix >= 0)

    if len(known) == 0:

        raise ValueError(
            "Hicbir kural veriyle desteklenmiyor."
        )

    completion_details = {}

    # Desteksiz kurallar.
    missing = np.argwhere(matrix < 0)

    for row, col in missing:

        position = np.array([row, col])

        # Kural tablosundaki komsuluk mesafesi.
        distances = np.abs(
            known - position
        ).sum(axis=1)

        nearest_positions = known[
            distances == distances.min()
        ]

        supports = np.array([
            support_matrix[r, c]
            for r, c in nearest_positions
        ])

        values = np.array([
            weighted_matrix[r, c]
            for r, c in nearest_positions
        ])

        estimate = float(
            np.average(
                values,
                weights=supports
            )
        )

        proposed = nearest_output(
            estimate,
            output_centers
        )

        # Her iki giris ekseni icin
        # monotonluk sinirlari.

        lower_candidates = []

        upper_candidates = []

        for r, c in known:

            if r <= row and c <= col:

                lower_candidates.append(
                    matrix[r, c]
                )

            if r >= row and c >= col:

                upper_candidates.append(
                    matrix[r, c]
                )

        lower = (
            max(lower_candidates)
            if lower_candidates else 0
        )

        upper = (
            min(upper_candidates)
            if upper_candidates
            else len(output_centers) - 1
        )

        if lower <= upper:

            assigned = int(
                np.clip(
                    proposed,
                    lower,
                    upper
                )
            )

            status = (
                "Neighbor_Completion_"
                "Order_Constrained"
            )

        else:

            # Mevcut destekli kurallar birbiriyle
            # celisiyorsa zorla degistirilmez.

            assigned = proposed

            status = (
                "Neighbor_Completion_"
                "Order_Conflict"
            )

        matrix[row, col] = assigned

        completion_details[
            (int(row), int(col))
        ] = {
            "Completion_Method": status,

            "Estimated_Output": estimate,

            "Neighbor_Rules": ";".join(
                f"{r + 1},{c + 1}"
                for r, c in nearest_positions
            ),

            "Lower_Bound": int(lower),
            "Upper_Bound": int(upper)
        }

    assert np.all(matrix >= 0)

    return matrix, completion_details


# ==========================================
# 5. KURAL MATRISI MONOTONLUK KONTROLU
# ==========================================

def audit_rule_matrix(matrix):

    own_diff = np.diff(
        matrix,
        axis=0
    )

    other_diff = np.diff(
        matrix,
        axis=1
    )

    return {
        "Own_Order_Violations": int(
            (own_diff < 0).sum()
        ),

        "Other_Order_Violations": int(
            (other_diff < 0).sum()
        )
    }


# ==========================================
# 6. ANA KURAL OLUSTURMA FONKSIYONU
# ==========================================

def generate_rules(train, candidate):

    use_other = candidate["Use_Other"]

    input_design = mf.create_input_design(
        train,
        own_count=candidate["Own_Count"],
        design=candidate["Input_Design"],
        use_other=use_other
    )

    output_design = mf.create_output_design(
        candidate["Output_Design"]
    )

    own_centers = input_design["Own"]

    other_centers = input_design["Other"]

    own_labels = mf.LABELS[
        len(own_centers)
    ]

    output_centers = output_design[
        "Centers"
    ]

    output_labels = output_design[
        "Labels"
    ]

    own_mu = mf.input_memberships(
        train["x4"],
        own_centers
    )

    if use_other:

        other_mu = mf.input_memberships(
            train["Other_Traffic"],
            other_centers
        )

        other_labels = mf.LABELS[
            len(other_centers)
        ]

    else:

        # Tek girisli modelde ikinci giris
        # kural ateslemesini etkilemez.

        other_mu = np.ones(
            (len(train), 1)
        )

        other_labels = ["Not_Used"]

    targets = train["y4"].to_numpy(
        dtype=float
    )

    shape = (
        own_mu.shape[1],
        other_mu.shape[1]
    )

    matrix = np.full(
        shape,
        -1,
        dtype=int
    )

    support_matrix = np.zeros(
        shape,
        dtype=float
    )

    weighted_matrix = np.full(
        shape,
        np.nan
    )

    records = []

    for i, j in product(
        range(shape[0]),
        range(shape[1])
    ):

        firing = np.minimum(
            own_mu[:, i],
            other_mu[:, j]
        )

        support = calculate_support(
            firing,
            targets
        )

        support_matrix[i, j] = support[
            "Total_Support"
        ]

        weighted_matrix[i, j] = support[
            "Weighted_Output"
        ]

        if (
            support["Support_Status"]
            != "Unsupported"
        ):

            matrix[i, j] = nearest_output(
                support["Weighted_Output"],
                output_centers
            )

        records.append({
            "Rule_ID":
                i * shape[1] + j + 1,

            "Input1_Index": i,

            "Input2_Index": j,

            "Input1_Set": own_labels[i],

            "Input2_Set": other_labels[j],

            **support
        })

    # Desteksiz hucreleri tamamla.

    matrix, completion_details = (
        complete_missing_rules(
            matrix,
            support_matrix,
            weighted_matrix,
            output_centers
        )
    )

    for record in records:

        i = record["Input1_Index"]
        j = record["Input2_Index"]

        output_index = matrix[i, j]

        record["Output_Index"] = (
            output_index
        )

        record["Output_Set"] = (
            output_labels[output_index]
        )

        record["Output_Center"] = (
            output_centers[output_index]
        )

        if record["Support_Status"] == (
            "Unsupported"
        ):

            record.update(
                completion_details[(i, j)]
            )

            record["Rule_Source"] = (
                "Completed"
            )

            record["Quantization_Error"] = (
                np.nan
            )

        else:

            record["Rule_Source"] = "Data"

            record["Completion_Method"] = (
                "Not_Required"
            )

            record["Quantization_Error"] = (
                abs(
                    record["Weighted_Output"]
                    - record["Output_Center"]
                )
            )

    rules = pd.DataFrame(records)

    assert len(rules) == candidate[
        "Rule_Count"
    ]

    assert np.all(matrix >= 0)

    assert np.all(
        matrix < len(output_centers)
    )

    assert rules["Rule_ID"].is_unique

    assert np.isfinite(
        rules["Total_Support"]
    ).all()

    audit = audit_rule_matrix(matrix)

    return {
        "Candidate": candidate,

        "Own_Centers": own_centers,

        "Other_Centers": other_centers,

        "Own_Labels": own_labels,

        "Other_Labels": other_labels,

        "Output_Design": output_design,

        "Rule_Matrix": matrix,

        "Rules": rules,

        "Audit": audit
    }


# ==========================================
# 7. KURAL TABLOSU
# ==========================================

def rule_table(model):

    matrix = model["Rule_Matrix"]

    labels = np.array(
        model["Output_Design"]["Labels"]
    )

    return pd.DataFrame(
        labels[matrix],

        index=model["Own_Labels"],

        columns=model["Other_Labels"]
    )


# ==========================================
# 8. ORNEK MODEL DENETIMI
# ==========================================

def main():

    df = load_data()

    splits = pd.read_csv(
        RESULTS / "11_inner_splits.csv"
    )

    # Bu asamada yalnizca ilk ic egitim
    # kati uzerinde matematiksel denetim.
    #
    # Nihai degerlendirmede her egitim
    # kati icin kurallar yeniden kurulacak.

    indices = splits.loc[

        (splits["Outer_Fold"] == 1)

        & (splits["Inner_Fold"] == 1)

        & (splits["Split"] == "Training"),

        "Row_Index"

    ].to_numpy(dtype=int)

    train = df.iloc[indices].copy()

    assert len(train) > 0

    candidates = mf.candidate_models()

    summaries = []

    all_rules = []

    print("=" * 75)
    print("VERI TABANLI KURAL OLUSTURMA")
    print("=" * 75)

    print(
        "Ornek egitim kati:",
        len(train)
    )

    print(
        "Toplam aday model:",
        len(candidates)
    )

    for candidate in candidates:

        model = generate_rules(
            train,
            candidate
        )

        rules = model["Rules"].copy()

        rules.insert(
            0,
            "Model_ID",
            candidate["Model_ID"]
        )

        all_rules.append(rules)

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
            == candidate["Rule_Count"]
        )

        summaries.append({

            **candidate,

            "Data_Supported_Rules":
                supported,

            "Weak_Support_Rules":
                weak,

            "Unsupported_Rules":
                unsupported,

            "Completed_Rules":
                unsupported,

            "Mean_Quantization_Error":
                rules[
                    "Quantization_Error"
                ].mean(),

            **model["Audit"]
        })

        print(
            f"{candidate['Model_ID']:48s} | "
            f"Kural={len(rules):2d} | "
            f"Destekli={supported:2d} | "
            f"Zayif={weak:2d} | "
            f"Desteksiz={unsupported:2d}"
        )

    summary = pd.DataFrame(
        summaries
    )

    summary.to_csv(
        RULE_RESULTS
        / "22_rule_generation_summary.csv",

        index=False,
        encoding="utf-8-sig"
    )

    pd.concat(
        all_rules,
        ignore_index=True
    ).to_csv(
        RULE_RESULTS
        / "23_all_candidate_rules.csv",

        index=False,
        encoding="utf-8-sig"
    )


    # ======================================
    # 9. AYRINTILI ORNEK: 15 KURALLI MODEL
    # ======================================

    example = next(

        candidate

        for candidate in candidates

        if candidate["Model_ID"] == (
            "Double_5x3__"
            "Traffic_Aware__"
            "Symmetric_5"
        )
    )

    model = generate_rules(
        train,
        example
    )

    rules = model["Rules"]

    rules.to_csv(
        RULE_RESULTS
        / "24_example_15_rules.csv",

        index=False,
        encoding="utf-8-sig"
    )

    table = rule_table(model)

    table.to_csv(
        RULE_RESULTS
        / "25_example_rule_matrix.csv",

        encoding="utf-8-sig"
    )

    print("\n" + "=" * 75)
    print("ORNEK 15 KURALLI MODEL")
    print("=" * 75)

    print(
        "Model:",
        example["Model_ID"]
    )

    print(
        "\nGiris 1 merkezleri:",
        model["Own_Centers"]
    )

    print(
        "Giris 2 merkezleri:",
        model["Other_Centers"]
    )

    print(
        "Cikis merkezleri:",
        model["Output_Design"]["Centers"]
    )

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

    print("\nKURAL DESTEK ANALIZI")

    print(
        rules[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nKURAL MATRISI")

    print(table.to_string())

    print("\nKURAL MATRISI DENETIMI")

    for key, value in (
        model["Audit"].items()
    ):

        print(key, ":", value)

    print("\n" + "=" * 75)
    print("ASAMA 4 TAMAMLANDI")
    print("=" * 75)

    print("Aday model:", len(candidates))

    print(
        "Toplam olusturulan kural:",
        sum(summary["Rule_Count"])
    )

    print(
        "Tum adaylarda kural tablosu dolu."
    )

    print(
        "Desteksiz kurallar etiketlendi."
    )

    print(
        "Zayif destekli kurallar etiketlendi."
    )

    print(
        "Dis degerlendirme verisi kullanilmadi."
    )

    print(
        "Henuz nihai model secilmedi."
    )

    print(
        "Henuz Mamdani tahmini yapilmadi."
    )

    print("\nTablolar:", RULE_RESULTS)


if __name__ == "__main__":

    main()
