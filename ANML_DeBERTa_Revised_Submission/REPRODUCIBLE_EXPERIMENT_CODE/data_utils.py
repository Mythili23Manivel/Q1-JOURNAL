"""Deterministic dataset preprocessing and stratified 72:8:20 splitting.

Replicates the exact data cleaning and stratified partitioning verified against
``drug_reviews_with_sentiment.csv`` (161,297 raw -> 112,329 cleaned ->
80,876 train / 8,987 validation / 22,466 test).
"""

from __future__ import annotations

import os
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset

LABEL_MAP = {"Negative": 0, "Neutral": 1, "Positive": 2}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}
CLASS_NAMES = ["Negative", "Neutral", "Positive"]


def verify_rating_sentiment_mapping(df: pd.DataFrame) -> None:
    """Verify deterministic mapping: 1-4 Negative, 5-7 Neutral, 8-10 Positive."""
    if "rating" not in df.columns:
        return
    expected = df["rating"].apply(
        lambda r: "Negative" if r <= 4 else ("Neutral" if r <= 7 else "Positive")
    )
    mismatches = int((df["sentiment"] != expected).sum())
    if mismatches > 0:
        raise ValueError(
            f"Found {mismatches} rows where sentiment does not match rating rule (1-4 Neg, 5-7 Neu, 8-10 Pos)."
        )


def load_and_clean_dataset(csv_path: str) -> pd.DataFrame:
    """Load the Drugs.com CSV, verify rating->sentiment provenance, and deduplicate."""
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["review", "sentiment"]).copy()
    verify_rating_sentiment_mapping(df)
    df = df.drop_duplicates(subset=["review"]).copy()
    df["review"] = df["review"].astype(str).str.strip()
    df = df[df["review"].str.len() > 0].copy()
    df["label"] = df["sentiment"].map(LABEL_MAP)
    df = df.dropna(subset=["label"]).reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    return df


def make_stratified_splits(
    df: pd.DataFrame, split_seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create the fixed stratified 72:8:20 train/validation/test split."""
    train_val_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=split_seed,
        stratify=df["label"],
    )
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=0.10,
        random_state=split_seed,
        stratify=train_val_df["label"],
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def save_split_manifests(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_dir: str,
) -> None:
    """Persist uniqueID split manifests so all models share identical splits."""
    os.makedirs(out_dir, exist_ok=True)
    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        part[["uniqueID", "label", "sentiment"]].to_csv(
            os.path.join(out_dir, f"{name}_ids.csv"), index=False
        )


class DrugReviewDataset(Dataset):
    """Pre-tokenized Dataset enabling mathematically identical dynamic batch padding."""

    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int = 512):
        enc = tokenizer(
            df["review"].tolist(),
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = df["label"].tolist()
        self.unique_ids = df["uniqueID"].tolist()
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
            "uniqueID": int(self.unique_ids[idx]),
        }


def dynamic_collate_fn(pad_id: int = 0):
    """Pad each batch only to the longest sequence in that batch (up to max_length)."""

    def _collate(batch):
        ids = torch.nn.utils.rnn.pad_sequence(
            [b["input_ids"] for b in batch], batch_first=True, padding_value=pad_id
        )
        mask = torch.nn.utils.rnn.pad_sequence(
            [b["attention_mask"] for b in batch], batch_first=True, padding_value=0
        )
        labels = torch.stack([b["labels"] for b in batch])
        uids = torch.tensor([b["uniqueID"] for b in batch], dtype=torch.long)
        return {
            "input_ids": ids,
            "attention_mask": mask,
            "labels": labels,
            "uniqueID": uids,
        }

    return _collate
