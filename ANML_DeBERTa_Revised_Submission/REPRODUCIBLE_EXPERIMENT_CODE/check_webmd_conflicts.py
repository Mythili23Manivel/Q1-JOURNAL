import html
import json
import os
import re
import sys
import pandas as pd

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(CODE_DIR))
WEBMD_CSV = os.path.join(BASE_DIR, "webmd_reviews.csv")
DRUGS_CSV = os.path.join(BASE_DIR, "drug_reviews_with_sentiment.csv")
OUT_JSON = os.path.join(BASE_DIR, "webmd_conflicts_audit.json")
OUT_CLEAN_CSV = os.path.join(BASE_DIR, "webmd_clean_test.csv")


def norm_alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", html.unescape(str(s)).lower()).strip()


def map_3class(sat: int) -> int:
    if sat <= 2:
        return 0  # Negative
    if sat == 3:
        return 1  # Neutral
    return 2      # Positive


def main() -> None:
    wdf = pd.read_csv(WEBMD_CSV)
    raw_rows = len(wdf)

    # Filter non-empty review text and valid Satisfaction in {1..5}
    wdf = wdf.dropna(subset=["Reviews"]).copy()
    wdf["Reviews_str"] = wdf["Reviews"].astype(str)
    wdf = wdf[wdf["Reviews_str"].str.strip().str.len() > 0].copy()
    nonempty_rows = len(wdf)

    wdf["sat_num"] = pd.to_numeric(wdf["Satisfaction"], errors="coerce")
    invalid_sat_rows = int((~wdf["sat_num"].isin([1, 2, 3, 4, 5])).sum())
    wdf = wdf[wdf["sat_num"].isin([1, 2, 3, 4, 5])].copy()
    wdf["sat_int"] = wdf["sat_num"].astype(int)
    wdf["label_3"] = wdf["sat_int"].map(map_3class)
    wdf["alnum_norm"] = wdf["Reviews_str"].map(norm_alnum)
    wdf = wdf[wdf["alnum_norm"].str.len() > 0].copy()

    # Conflict check on exact text (Reviews_str)
    exact_grp = wdf.groupby("Reviews_str").agg(
        row_count=("sat_int", "size"),
        n_sat=("sat_int", "nunique"),
        n_lbl=("label_3", "nunique"),
    )
    exact_dup_texts = int((exact_grp["row_count"] > 1).sum())
    exact_conflict_sat_texts = exact_grp[exact_grp["n_sat"] > 1]
    exact_conflict_lbl_texts = exact_grp[exact_grp["n_lbl"] > 1]
    exact_conflict_sat_rows = int(exact_conflict_sat_texts["row_count"].sum())
    exact_conflict_lbl_rows = int(exact_conflict_lbl_texts["row_count"].sum())

    # Conflict check on normalized text (alnum_norm)
    alnum_grp = wdf.groupby("alnum_norm").agg(
        row_count=("sat_int", "size"),
        n_sat=("sat_int", "nunique"),
        n_lbl=("label_3", "nunique"),
    )
    alnum_dup_texts = int((alnum_grp["row_count"] > 1).sum())
    alnum_conflict_sat_texts = alnum_grp[alnum_grp["n_sat"] > 1]
    alnum_conflict_lbl_texts = alnum_grp[alnum_grp["n_lbl"] > 1]
    alnum_conflict_sat_rows = int(alnum_conflict_sat_texts["row_count"].sum())
    alnum_conflict_lbl_rows = int(alnum_conflict_lbl_texts["row_count"].sum())

    # Remove ALL reviews with conflicting Satisfaction scores (alnum_norm level, which is a strict superset of exact)
    conflicting_alnums = set(alnum_conflict_sat_texts.index)
    no_conflict = wdf[~wdf["alnum_norm"].isin(conflicting_alnums)].copy()

    # Deduplicate consistent duplicates by alnum_norm
    dedup_clean = no_conflict.drop_duplicates(subset=["alnum_norm"]).copy()

    # Remove Drugs.com overlaps (alnum_norm + raw)
    drugs_df = pd.read_csv(DRUGS_CSV).dropna(subset=["review", "sentiment"]).drop_duplicates(subset=["review"])
    d_aln = set(drugs_df["review"].astype(str).map(norm_alnum))
    drugs_overlap_removed = int(dedup_clean["alnum_norm"].isin(d_aln).sum())
    final_df = dedup_clean[~dedup_clean["alnum_norm"].isin(d_aln)].copy()
    final_df = final_df.reset_index(drop=True)
    final_df["webmd_id"] = final_df.index

    # Save clean evaluation CSV
    save_cols = ["webmd_id", "Drug", "Condition", "Reviews_str", "sat_int", "label_3"]
    final_df[save_cols].rename(columns={"Reviews_str": "review", "sat_int": "rating", "label_3": "y_true"}).to_csv(
        OUT_CLEAN_CSV, index=False
    )

    vc = final_df["label_3"].value_counts().sort_index()
    tot = len(final_df)
    summary = {
        "raw_rows": int(raw_rows),
        "nonempty_text_rows": int(nonempty_rows),
        "invalid_satisfaction_dropped": invalid_sat_rows,
        "valid_text_and_sat_rows": int(len(wdf)),
        "exact_unique_texts": int(len(exact_grp)),
        "exact_duplicate_unique_texts": exact_dup_texts,
        "exact_conflicting_satisfaction_unique_texts": int(len(exact_conflict_sat_texts)),
        "exact_conflicting_satisfaction_rows": exact_conflict_sat_rows,
        "exact_conflicting_3class_unique_texts": int(len(exact_conflict_lbl_texts)),
        "exact_conflicting_3class_rows": exact_conflict_lbl_rows,
        "alnum_unique_texts": int(len(alnum_grp)),
        "alnum_duplicate_unique_texts": alnum_dup_texts,
        "alnum_conflicting_satisfaction_unique_texts": int(len(alnum_conflict_sat_texts)),
        "alnum_conflicting_satisfaction_rows": alnum_conflict_sat_rows,
        "alnum_conflicting_3class_unique_texts": int(len(alnum_conflict_lbl_texts)),
        "alnum_conflicting_3class_rows": alnum_conflict_lbl_rows,
        "consistent_unique_before_drugs_overlap": int(len(dedup_clean)),
        "drugs_com_overlap_removed": drugs_overlap_removed,
        "final_clean_webmd_rows": int(tot),
        "final_class_counts": {
            "Negative (0, sat 1-2)": int(vc.get(0, 0)),
            "Neutral (1, sat 3)": int(vc.get(1, 0)),
            "Positive (2, sat 4-5)": int(vc.get(2, 0)),
        },
        "final_class_pct": {
            "Negative": round(float(vc.get(0, 0)) * 100.0 / tot, 2),
            "Neutral": round(float(vc.get(1, 0)) * 100.0 / tot, 2),
            "Positive": round(float(vc.get(2, 0)) * 100.0 / tot, 2),
        },
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
