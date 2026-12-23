from collections import Counter
import pandas as pd

from shared_utils.constants import COUNTRY_CODE_COLUMN, COUNTRY_COLUMN


def _args_to_dfs(args) -> list[pd.DataFrame]:
    return list(args[0]) if isinstance(args[0], (list, tuple)) else list(args)


def merge_outer(*args, on=None, suffixes: list[str | None] | None = None):
    """
    :type args: pd.DataFrame | iter[pd.DataFrame]
    :param on: str | list[str] | None
    :param suffixes: list[str | None] | None
    """

    dfs: list[pd.DataFrame] = _args_to_dfs(args)

    if suffixes is None:
        suffixes = [None for _ in dfs]

    suffixes = list(suffixes)

    for i in range(len(suffixes)):
        if suffixes[i] is None:
            suffixes[i] = chr(ord("A") + i)
        if suffixes[i] != "":
            suffixes[i] = "_" + suffixes[i]

    if on is None:
        on_cols = set()
    elif isinstance(on, str):
        on_cols = {on}
    else:
        on_cols = set(on)

    if on is not None:
        # Find duplicated column names (excluding join cols)
        counts = Counter()

        for df in dfs:
            counts.update(col for col in df.columns if col not in on_cols)

        duplicated = {
            col
            for col, count in counts.items()
            if count > 1
        }

        # Rename duplicates
        renamed_dfs = []

        for df, suf in zip(dfs, suffixes):
            rename_map = {
                col: col + suf
                for col in df.columns
                if col in duplicated
            }

            renamed_dfs.append(
                df.rename(columns=rename_map),
            )
    else:
        renamed_dfs = dfs

    # Merge all dfs
    result = renamed_dfs[0]

    for df in renamed_dfs[1:]:
        result = result.merge(
            df,
            how="outer",
            on=on,
        )

    return result


def check_country_names(*args):
    dfs = _args_to_dfs(args)

    df_merged: pd.DataFrame = merge_outer(dfs, on=COUNTRY_CODE_COLUMN)

    country_columns = [col_name for col_name in df_merged.columns.to_list()
        if col_name.startswith(COUNTRY_COLUMN) and col_name != COUNTRY_CODE_COLUMN]

    def compare(r, key1, key2):
        if key1 >= key2:
            return

        if pd.isna(r[key1]) or pd.isna(r[key2]):
            return

        if r[key1] != r[key2]:
            print(
                f"Country name mismatch for country code {r[COUNTRY_CODE_COLUMN]}: "
                f"{r[key1]} vs {r[key2]}",
            )

    for row in df_merged.iterrows():
        row = row[1]

        for i in range(len(country_columns)):
            for j in range(i + 1, len(country_columns)):
                compare(row, country_columns[i], country_columns[j])