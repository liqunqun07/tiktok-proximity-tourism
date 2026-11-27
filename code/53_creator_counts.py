"""Summarise the number of sampled videos per creator for Appendix Table A6."""
from __future__ import annotations

import pandas as pd

from common import ROOT, TABLES, load_sample

KEY = "video_info.video_id"
CREATOR = "author_info.author_id"


def creator_counts() -> pd.DataFrame:
    sample = load_sample()
    authors = pd.read_csv(ROOT / "data/processed/01_cleaned.csv",
                          usecols=[KEY, CREATOR], dtype="string")
    videos = pd.DataFrame({KEY: sample[KEY].astype("string")})
    linked = videos.merge(authors, on=KEY, how="left", validate="one_to_one")
    ids = linked[CREATOR].str.strip()
    if ids.isna().any() or ids.isin(["", "0", "nan", "None", "null"]).any():
        raise ValueError("Creator identifiers are missing from the analytic sample")
    counts = ids.value_counts()
    total = len(counts)
    result = pd.DataFrame({
        "videos_per_creator": ["One video", "Two videos", "More than two videos"],
        "creators": [int((counts == 1).sum()), int((counts == 2).sum()), int((counts > 2).sum())],
        "total_creators": total,
    })
    result["share_percent"] = (100 * result["creators"] / total).round(2)
    return result


if __name__ == "__main__":
    result = creator_counts()
    result.to_csv(TABLES / "table_creator_counts.csv", index=False)
    print(result.to_string(index=False))
