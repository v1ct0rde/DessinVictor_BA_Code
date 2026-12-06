"""Loads the base dataset: Steam Games Dataset (FronkonGames), state of early March 2026 (games.csv)."""
import csv

import pandas as pd

from settings import path

COLUMNS = ["AppID", "Name", "Release date", "Developers", "Publishers", "Genres", "Tags",
           "Positive", "Negative", "Estimated owners", "Price", "Categories"]


def fixed_header(file):
    """The header merges "Discount" and "DLC count" into "DiscountDLC count"; split it."""
    with open(file, newline="", encoding="utf-8") as f:
        hdr = next(csv.reader(f))
    i = hdr.index("DiscountDLC count")
    return hdr[:i] + ["Discount", "DLC count"] + hdr[i + 1:]


def load_games(columns=COLUMNS, file=None):
    file = file or path("base_dataset")
    df = pd.read_csv(file, header=None, skiprows=1, names=fixed_header(file), usecols=columns,
                     dtype={"Developers": str, "Publishers": str, "Genres": str, "Tags": str, "Categories": str},
                     keep_default_na=False)
    df["release"] = pd.to_datetime(df["Release date"], format="%b %d, %Y", errors="coerce")
    missing = df["release"].isna()
    df.loc[missing, "release"] = pd.to_datetime(df.loc[missing, "Release date"], format="%b %Y", errors="coerce")
    df["year"] = df["release"].dt.year
    return df
