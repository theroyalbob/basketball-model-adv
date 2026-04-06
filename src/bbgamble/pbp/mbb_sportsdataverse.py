from __future__ import annotations

import polars as pl


def load_raw_mbb_pbp(*, seasons: list[int]) -> pl.DataFrame:
     """
     Load NCAA men's basketball play-by-play via sportsdataverse.
 
     The upstream library can return Polars directly; we keep this isolated so we can
     swap sources later without touching the rest of the pipeline.
     """
     try:
         from sportsdataverse import mbb  # type: ignore
     except Exception as e:  # pragma: no cover
         raise RuntimeError(
             "sportsdataverse import failed. Install with `pip install sportsdataverse`."
         ) from e
 
     # According to sdv-py docs, return_as_pandas=False yields Polars.
     df = mbb.load_mbb_pbp(seasons=seasons, return_as_pandas=False)
     if isinstance(df, pl.DataFrame):
         return df
     return pl.from_pandas(df)
