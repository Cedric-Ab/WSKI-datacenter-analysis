import os

import pandas as pd

from analysis import bivariate
from shared_utils import country_codes
from shared_utils.constants import COUNTRY_CODE_COLUMN, COUNTRY_COLUMN, GDP_COLUMN
from shared_utils.df_utils import check_country_names, merge_outer
from parsing.html_table_parser import parse_html_table_rows

path_raw_data_kaggle = "kaggle-Countries_by_gdp.csv"
path_raw_data_worldbank = "worldbank-API_NY.GDP.MKTP.CD_DS2_en_excel_v2_255534.xls"
path_raw_data_worldometers = "worldometers_raw_data.txt"

data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "gdp")
path_raw_data_kaggle = os.path.join(data_dir, path_raw_data_kaggle)
path_raw_data_worldbank = os.path.join(data_dir, path_raw_data_worldbank)
path_raw_data_worldometers = os.path.join(data_dir, path_raw_data_worldometers)


def parse_kaggle() -> pd.DataFrame:
    df = pd.read_csv(path_raw_data_kaggle, encoding="utf-8")
    columns = {str(column).strip().casefold(): column for column in df.columns}
    if "country" not in columns or "gdp (full value)" not in columns:
        raise ValueError("Kaggle GDP CSV must contain Country and GDP (Full Value) columns")
    df = df.rename(columns={
        columns["country"]: COUNTRY_COLUMN,
        columns["gdp (full value)"]: GDP_COLUMN,
    })

    df[COUNTRY_COLUMN] = df[COUNTRY_COLUMN].apply(country_codes.normalize_country_name)
    df[COUNTRY_CODE_COLUMN] = df[COUNTRY_COLUMN].apply(country_codes.country_to_iso2)

    return df[[COUNTRY_COLUMN, COUNTRY_CODE_COLUMN, GDP_COLUMN]]


def parse_worldbank() -> pd.DataFrame:
    NON_COUNTRIES = {
        "Africa Eastern and Southern",
        "Africa Western and Central",
        "Arab World",
        "Central Europe and the Baltics",
        "Channel Islands",
        "Caribbean small states",
        "East Asia & Pacific",
        "East Asia & Pacific (excluding high income)",
        "Early-demographic dividend",
        "Europe & Central Asia",
        "Europe & Central Asia (excluding high income)",
        "Euro area",
        "European Union",
        "Fragility, Conflict, and Violence (FCV) situations",
        "High income",
        "Heavily indebted poor countries (HIPC)",
        "IBRD only",
        "IDA & IBRD total",
        "IDA total",
        "IDA blend",
        "IDA only",
        "Not classified",
        "Latin America & Caribbean",
        "Latin America & Caribbean (excluding high income)",
        "Least developed countries: UN classification",
        "Low income",
        "Lower middle income",
        "Low & middle income",
        "Late-demographic dividend",
        "Middle income",
        "Middle East, North Africa, Afghanistan & Pakistan",
        "Middle East, North Africa, Afghanistan & Pakistan (excluding high income)",
        "North America",
        "OECD members",
        "Other small states",
        "Pacific island small states",
        "Post-demographic dividend",
        "Pre-demographic dividend",
        "South Asia",
        "Small states",
        "Sub-Saharan Africa",
        "Sub-Saharan Africa (excluding high income)",
        "Upper middle income",
        "World",
        "East Asia & Pacific (IDA & IBRD countries)",
        "Europe & Central Asia (IDA & IBRD countries)",
        "Latin America & the Caribbean (IDA & IBRD countries)",
        "Middle East, North Africa, Afghanistan & Pakistan (IDA & IBRD)",
        "South Asia (IDA & IBRD)",
        "Sub-Saharan Africa (IDA & IBRD countries)",
    }

    raw_df = pd.read_excel(path_raw_data_worldbank, sheet_name=0, header=None)
    header_index = None
    for index, row in raw_df.iterrows():
        labels = {str(value).strip().casefold() for value in row if pd.notna(value)}
        if {"country name", "country code"}.issubset(labels):
            header_index = index
            break
    if header_index is None:
        raise ValueError("World Bank workbook is missing the Country Name and Country Code headers")

    df = raw_df.iloc[header_index + 1:].copy()
    df.columns = [str(value).strip() if pd.notna(value) else "" for value in raw_df.iloc[header_index]]
    columns = {str(column).strip().casefold(): column for column in df.columns}
    country_name_column = columns["country name"]
    country_code_column = columns["country code"]
    year_columns = []
    for column in df.columns:
        try:
            year = float(str(column).strip())
        except ValueError:
            continue
        if year.is_integer() and 1000 <= year <= 9999:
            year_columns.append(column)
    if not year_columns:
        raise ValueError("World Bank workbook does not contain year columns")

    df = df[~df[country_name_column].isin(NON_COUNTRIES)]
    year_columns.sort(key=lambda column: int(float(str(column).strip())))
    latest_year = next((year for year in reversed(year_columns)
                        if pd.to_numeric(df[year], errors="coerce").notna().any()), None)
    if latest_year is None:
        raise ValueError("World Bank workbook does not contain GDP values for any year")

    df = df.rename(columns={
        country_name_column: COUNTRY_COLUMN,
        country_code_column: COUNTRY_CODE_COLUMN,
        latest_year: GDP_COLUMN
    })

    df[COUNTRY_COLUMN] = df[COUNTRY_COLUMN].apply(country_codes.normalize_country_name)
    df[COUNTRY_CODE_COLUMN] = df[COUNTRY_COLUMN].apply(country_codes.country_to_iso2)

    df = df[[COUNTRY_COLUMN, COUNTRY_CODE_COLUMN, GDP_COLUMN]]
    df[GDP_COLUMN] = pd.to_numeric(df[GDP_COLUMN], errors="coerce")
    df = df.dropna(subset=[GDP_COLUMN], how="any")

    return df[[COUNTRY_COLUMN, COUNTRY_CODE_COLUMN, GDP_COLUMN]]


def parse_worldometers() -> pd.DataFrame:
    with open(path_raw_data_worldometers, "r", encoding="utf-8") as raw_file:
        raw_data = raw_file.read()

    rows = parse_html_table_rows(raw_data, prefer_data_order=False)
    data = [
        (row[1], row[3] if len(row) > 3 and row[3] else row[2])
        for row in rows
        if len(row) >= 3 and row[1] and row[2]
    ]
    if not data:
        raise ValueError(f"No country and GDP rows found in {path_raw_data_worldometers}")

    df = pd.DataFrame(data, columns=[COUNTRY_COLUMN, GDP_COLUMN])
    df[GDP_COLUMN] = pd.to_numeric(
        df[GDP_COLUMN].str.replace(r"[$,]", "", regex=True),
        errors="coerce",
    )
    df = df.dropna(subset=[GDP_COLUMN])
    if df.empty:
        raise ValueError(f"No numeric GDP values found in {path_raw_data_worldometers}")
    df[GDP_COLUMN] = df[GDP_COLUMN].astype("int64")
    df[COUNTRY_COLUMN] = df[COUNTRY_COLUMN].apply(country_codes.normalize_country_name)
    df[COUNTRY_CODE_COLUMN] = df[COUNTRY_COLUMN].apply(country_codes.country_to_iso2)
    df = df[[COUNTRY_CODE_COLUMN, COUNTRY_COLUMN, GDP_COLUMN]]

    return df


def merged_data_sets():
    df_kaggle = parse_kaggle()
    df_worldbank = parse_worldbank()
    df_worldometers = parse_worldometers()

    check_country_names(df_kaggle, df_worldbank, df_worldometers)

    df_merged = merge_outer(
        df_kaggle,
        df_worldbank,
        df_worldometers,
        on=[COUNTRY_CODE_COLUMN, COUNTRY_COLUMN],
        suffixes=["kaggle", "worldbank", "worldometers"],
    )
    return df_merged


def compare_data_sets():
    df = merged_data_sets()

    print(df.to_string())

    gdp1 = f"{GDP_COLUMN}_kaggle"
    # gdp1 = f"{GDP_COLUMN}_worldbank"
    gdp2 = f"{GDP_COLUMN}_worldbank"
    # gdp2 = f"{GDP_COLUMN}_worldometers"

    bivariate.bivariate_analysis(df.dropna(subset=[gdp1, gdp2]),
                                 gdp1, gdp2)


def get_data() -> pd.DataFrame:
    return (parse_worldometers()
            .dropna(subset=[GDP_COLUMN], how="any"))


if __name__ == "__main__":
    compare_data_sets()
