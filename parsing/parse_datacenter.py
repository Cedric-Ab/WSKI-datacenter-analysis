import os.path

import pandas as pd

from shared_utils import country_codes
from shared_utils.constants import COUNTRY_CODE_COLUMN, COUNTRY_COLUMN, DATACENTERS_COLUMN
from parsing.html_table_parser import parse_html_table_rows

path_raw_data = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "datacenters",
                             "raw-html-data.txt")


def parse_raw_html_data():
    with open(path_raw_data, "r", encoding="utf-8") as raw_file:
        raw_data = raw_file.read()

    data = [(row[0], row[1]) for row in parse_html_table_rows(raw_data)
            if len(row) >= 2 and row[0] and row[1]]
    if not data:
        raise ValueError(f"No country and datacenter rows found in {path_raw_data}")
    return data


def data_to_df(data: list[tuple]) -> pd.DataFrame:
    df = pd.DataFrame(data, columns=[COUNTRY_COLUMN, DATACENTERS_COLUMN])
    df[DATACENTERS_COLUMN] = df[DATACENTERS_COLUMN].astype(int)

    df[COUNTRY_COLUMN] = df[COUNTRY_COLUMN].apply(country_codes.normalize_country_name)
    df[COUNTRY_CODE_COLUMN] = df[COUNTRY_COLUMN].apply(country_codes.country_to_iso2)

    return df[[COUNTRY_CODE_COLUMN, COUNTRY_COLUMN, DATACENTERS_COLUMN]]


def get_data() -> pd.DataFrame:
    data = parse_raw_html_data()
    return data_to_df(data)


if __name__ == "__main__":
    print(get_data().to_string())
