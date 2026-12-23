import os

import pandas as pd

from analysis import bivariate
from shared_utils import country_codes
from shared_utils.constants import COUNTRY_CODE_COLUMN, COUNTRY_COLUMN, ENERGY_PRICE_COLUMN
from shared_utils.df_utils import check_country_names, merge_outer

path_raw_data_bestbroad_banddeals = "bestbroad-banddeals-global-electricity-per-kwh-pricing-2021.xlsx"
path_raw_data_statista = ("statista-strompreise_privater_haushalte_in_ausgewahlten_landern_weltweit"
                          "_im_jahr_2025_in_us-dollar_pro_kilowattstunde.xlsx")

data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "energy_prices")
path_raw_data_bestbroad_banddeals = os.path.join(data_dir, path_raw_data_bestbroad_banddeals)
path_raw_data_statista = os.path.join(data_dir, path_raw_data_statista)


def parse_bestbroad_banddeals():
    raw_df = pd.read_excel(path_raw_data_bestbroad_banddeals, sheet_name=0, header=None)
    required_headers = {"country name", "country code", "average price of 1kw/h (usd)"}
    header_index = None
    for index, row in raw_df.iterrows():
        labels = {str(value).strip().casefold() for value in row if pd.notna(value)}
        if required_headers.issubset(labels):
            header_index = index
            break
    if header_index is None:
        raise ValueError(f"Expected country and price headers were not found in {path_raw_data_bestbroad_banddeals}")

    df = raw_df.iloc[header_index + 1:].copy()
    df.columns = [str(value).strip() if pd.notna(value) else "" for value in raw_df.iloc[header_index]]
    columns = {str(column).strip().casefold(): column for column in df.columns}
    df = df.rename(columns={
        columns["country name"]: COUNTRY_COLUMN,
        columns["country code"]: COUNTRY_CODE_COLUMN,
        columns["average price of 1kw/h (usd)"]: ENERGY_PRICE_COLUMN,
    })

    df[COUNTRY_COLUMN] = df[COUNTRY_COLUMN].apply(country_codes.normalize_country_name)
    df[COUNTRY_CODE_COLUMN] = df[COUNTRY_COLUMN].apply(country_codes.country_to_iso2)

    df[ENERGY_PRICE_COLUMN] = pd.to_numeric(df[ENERGY_PRICE_COLUMN], errors="coerce")
    df = df.dropna(subset=[COUNTRY_COLUMN, ENERGY_PRICE_COLUMN])
    if df.empty:
        raise ValueError(f"No country and energy price rows found in {path_raw_data_bestbroad_banddeals}")
    return df[[COUNTRY_CODE_COLUMN, COUNTRY_COLUMN, ENERGY_PRICE_COLUMN]]


def parse_statista():
    workbook = pd.read_excel(path_raw_data_statista, sheet_name=None, header=None)
    best_candidate = None
    sheets = workbook.values() if isinstance(workbook, dict) else [workbook]
    for raw_df in sheets:
        for country_column in raw_df.columns:
            for price_column in raw_df.columns:
                if country_column == price_column:
                    continue
                countries = raw_df[country_column].astype("string").str.strip()
                prices = pd.to_numeric(raw_df[price_column], errors="coerce")
                valid = countries.notna() & countries.ne("") & prices.notna()
                if best_candidate is None or valid.sum() > best_candidate[0]:
                    best_candidate = (valid.sum(), valid, countries, prices)

    if best_candidate is None or best_candidate[0] == 0:
        raise ValueError(f"No country and energy price rows found in {path_raw_data_statista}")

    _, valid, countries, prices = best_candidate
    df = pd.DataFrame({COUNTRY_COLUMN: countries[valid], ENERGY_PRICE_COLUMN: prices[valid]})
    df = df[~df[COUNTRY_COLUMN].str.casefold().isin({"country", "land", "countries"})]

    df[COUNTRY_COLUMN] = df[COUNTRY_COLUMN].apply(country_codes.normalize_country_name)
    df[COUNTRY_CODE_COLUMN] = df[COUNTRY_COLUMN].apply(country_codes.country_to_iso2)

    if df.empty:
        raise ValueError(f"No valid country and energy price rows found in {path_raw_data_statista}")
    return df[[COUNTRY_CODE_COLUMN, COUNTRY_COLUMN, ENERGY_PRICE_COLUMN]]


def merged_data_sets():
    df_bb = parse_bestbroad_banddeals()
    df_statista = parse_statista()

    check_country_names(df_bb, df_statista)

    df_merged = merge_outer(
        df_bb,
        df_statista,
        on=[COUNTRY_CODE_COLUMN, COUNTRY_COLUMN],
        suffixes=["bb", "statista"],
    )
    return df_merged


def compare_data_sets():
    df = merged_data_sets()

    print(df.to_string())
    bivariate.bivariate_analysis(
        df.dropna(subset=[f"{ENERGY_PRICE_COLUMN}_bb", f"{ENERGY_PRICE_COLUMN}_statista"]),
        f"{ENERGY_PRICE_COLUMN}_bb",
        f"{ENERGY_PRICE_COLUMN}_statista",
    )


def get_data():
    return parse_bestbroad_banddeals()


if __name__ == "__main__":
    compare_data_sets()
