import html
import json
import os
import re
import urllib.request
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DRUGS_CSV = os.path.join(BASE_DIR, "drug_reviews_with_sentiment.csv")
OUT_JSON = os.path.join(BASE_DIR, "webmd_audit.json")
OUT_CSV = os.path.join(BASE_DIR, "webmd_reviews.csv")


def norm_alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", html.unescape(str(s)).lower()).strip()


def norm_lower(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(str(s)).strip().lower())


def main() -> None:
    report = {"openml_id": 43683}
    # 1. Fetch OpenML dataset metadata (licence, description, url)
    meta_url = "https://www.openml.org/api/v1/json/data/43683"
    with urllib.request.urlopen(meta_url, timeout=60) as resp:
        meta = json.loads(resp.read().decode("utf-8"))["data_set_description"]
    report["name"] = meta.get("name")
    report["licence"] = meta.get("licence")
    report["url"] = meta.get("url")
    report["format"] = meta.get("format")
    report["file_id"] = meta.get("file_id")
    report["description_snippet"] = str(meta.get("description", ""))[:500]
    print("OpenML Name:", report["name"], "| Licence:", report["licence"], "| Format:", report["format"])

    # 2. Load dataset via sklearn fetch_openml (or direct URL fallback)
    if os.path.exists(OUT_CSV):
        print(f"Using cached {OUT_CSV}")
        wdf = pd.read_csv(OUT_CSV)
    else:
        print("Fetching OpenML 43683...")
        from sklearn.datasets import fetch_openml
        bun = fetch_openml(data_id=43683, as_frame=True, parser="auto")
        wdf = bun.frame
        wdf.to_csv(OUT_CSV, index=False)
        print(f"Saved {len(wdf)} rows to {OUT_CSV}")

    report["raw_rows"] = int(len(wdf))
    report["columns"] = list(wdf.columns)
    report["null_counts"] = {str(c): int(wdf[c].isna().sum()) for c in wdf.columns}

    # Show sample value counts for rating-like columns
    rating_info = {}
    for col in wdf.columns:
        cl = col.lower()
        if any(k in cl for k in ("satisf", "effect", "ease", "rating", "useful", "star")):
            vc = wdf[col].value_counts(dropna=False).head(15)
            rating_info[col] = {str(k): int(v) for k, v in vc.items()}
    report["rating_value_counts"] = rating_info

    # Inspect review text column
    text_col = None
    for cand in ("Reviews", "Review", "reviews", "review", "text"):
        if cand in wdf.columns:
            text_col = cand
            break
    report["text_col"] = text_col

    if text_col is not None:
        nonempty = wdf.dropna(subset=[text_col]).copy()
        nonempty[text_col] = nonempty[text_col].astype(str)
        nonempty = nonempty[nonempty[text_col].str.strip().str.len() > 0]
        report["nonempty_text_rows"] = int(len(nonempty))
        report["unique_raw_reviews_webmd"] = int(nonempty[text_col].nunique())

        # Check overlap with Drugs.com (all 112,329 unique reviews)
        drugs_df = pd.read_csv(DRUGS_CSV).dropna(subset=["review", "sentiment"]).drop_duplicates(subset=["review"])
        d_raw = set(drugs_df["review"].astype(str))
        d_low = set(drugs_df["review"].astype(str).map(norm_lower))
        d_aln = set(drugs_df["review"].astype(str).map(norm_alnum))

        w_raw_in = nonempty[text_col].isin(d_raw)
        w_low_in = nonempty[text_col].map(norm_lower).isin(d_low)
        w_aln_in = nonempty[text_col].map(norm_alnum).isin(d_aln)
        report["overlap_with_drugs_com"] = {
            "raw_exact": int(w_raw_in.sum()),
            "unesc_lower": int(w_low_in.sum()),
            "alnum_norm": int(w_aln_in.sum()),
            "alnum_norm_pct": round(float(w_aln_in.mean() * 100.0), 4),
        }

        # Deduplicated WebMD after removing alnum_norm overlaps with Drugs.com + internal exact duplicates
        dedup = nonempty.drop_duplicates(subset=[text_col]).copy()
        dedup["_aln"] = dedup[text_col].map(norm_alnum)
        dedup_clean = dedup[~dedup["_aln"].isin(d_aln)].copy()
        report["webmd_dedup_before_overlap_removal"] = int(len(dedup))
        report["webmd_clean_after_overlap_removal"] = int(len(dedup_clean))

        if "Satisfaction" in dedup_clean.columns:
            sat = pd.to_numeric(dedup_clean["Satisfaction"], errors="coerce")
            valid_sat = sat.isin([1, 2, 3, 4, 5])
            report["clean_valid_satisfaction_1to5_rows"] = int(valid_sat.sum())
            sat_vc = sat[valid_sat].astype(int).value_counts().sort_index()
            report["clean_satisfaction_counts"] = {int(k): int(v) for k, v in sat_vc.items()}
            # Proposed 3-class mapping matching Drugs.com 1-4 / 5-7 / 8-10 thirds/valence:
            # 1-2 -> Negative, 3 -> Neutral, 4-5 -> Positive
            neg = int((sat[valid_sat].isin([1, 2])).sum())
            neu = int((sat[valid_sat] == 3).sum())
            pos = int((sat[valid_sat].isin([4, 5])).sum())
            tot = max(1, neg + neu + pos)
            report["proposed_3class_counts"] = {
                "Negative (1-2)": neg,
                "Neutral (3)": neu,
                "Positive (4-5)": pos,
                "Negative_pct": round(neg * 100.0 / tot, 2),
                "Neutral_pct": round(neu * 100.0 / tot, 2),
                "Positive_pct": round(pos * 100.0 / tot, 2),
            }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
