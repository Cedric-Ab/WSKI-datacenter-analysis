import pycountry

COUNTRY_ALIASES = {
    "Czech Republic (Czechia)": "Czechia",
    "Czech Republic": "Czechia",
    "Palestine": "Palestine, State of",
    "State of Palestine": "Palestine, State of",
    "US Virgin Islands": "Virgin Islands, U.S.",
    "U.S. Virgin Islands": "Virgin Islands, U.S.",
    "Virgin Islands (U.S.)": "Virgin Islands, U.S.",
    "Virgin Islands (British)": "Virgin Islands, British",
    "British Virgin Islands": "Virgin Islands, British",
    "Faeroe Islands": "Faroe Islands",
    "Ivory Coast": "Côte d'Ivoire",
    "Reunion": "Réunion",
    "Turks and Caicos": "Turks and Caicos Islands",
    "Sint Maarten": "Sint Maarten (Dutch part)",
    "St. Vincent & Grenadines": "Saint Vincent and the Grenadines",
    "Sao Tome & Principe": "Sao Tome and Principe",
    "São Tomé and Príncipe": "Sao Tome and Principe",
    "Saint Kitts & Nevis": "Saint Kitts and Nevis",
    "Saint Martin": "Saint Martin (French part)",
    "St. Martin (French part)": "Saint Martin (French part)",
    "Saint-Martin (France)": "Saint Martin (French part)",
    "Micronesia": "Micronesia, Federated States of",
    "Micronesia (Federated States of)": "Micronesia, Federated States of",
    "Russia": "Russian Federation",
    "Turkey": "Türkiye",
    "Turkey (Türkiye)": "Türkiye",
    "USA": "United States",
    "DR Congo": "Congo, The Democratic Republic of the",
    "Congo (Democratic Republic of)": "Congo, The Democratic Republic of the",
    "Democratic Republic of the Congo": "Congo, The Democratic Republic of the",
    "Congo, Dem. Rep.": "Congo, The Democratic Republic of the",
    "Republic of the Congo": "Congo",
    "Congo, Rep.": "Congo",
    "Brunei": "Brunei Darussalam",
    "Bahamas, The": "Bahamas",
    "Cote d'Ivoire": "Côte d'Ivoire",
    "Curacao": "Curaçao",
    "Egypt, Arab Rep.": "Egypt",
    "Micronesia, Fed. Sts.": "Micronesia, Federated States of",
    "Gambia, The": "Gambia",
    "Hong Kong SAR, China": "Hong Kong",
    "Iran, Islamic Rep.": "Iran",
    "St. Kitts and Nevis": "Saint Kitts and Nevis",
    "Korea, Rep.": "South Korea",
    "Lao PDR": "Laos",
    "Lao People's Democratic Republic": "Laos",
    "St. Lucia": "Saint Lucia",
    "Macao SAR, China": "Macao",
    "Naoero": "Nauru",
    "Nauru (Naoero)": "Nauru",
    "Puerto Rico (US)": "Puerto Rico",
    "West Bank and Gaza": "Palestine, State of",
    "Somalia, Fed. Rep.": "Somalia",
    "Turkiye": "Türkiye",
    "St. Vincent and the Grenadines": "Saint Vincent and the Grenadines",
    "Venezuela, RB": "Venezuela",
    "Viet Nam": "Vietnam",
    "Slovak Republic": "Slovakia",
    "Syrian Arab Republic": "Syria",
    "Kyrgyz Republic": "Kyrgyzstan",
    "Macedonia": "North Macedonia",
    "St. Pierre and Miquelon": "Saint Pierre and Miquelon",
    "Macau": "Macao",
    "Saint Barthélemy (St. Barts)": "Saint Barthélemy",
    "Caribbean Netherlands": "Bonaire, Sint Eustatius and Saba",
    "Cape Verde": "Cabo Verde",
    "The Netherlands": "Netherlands",
    "Falkland Islands": "Falkland Islands (Malvinas)",
    "Saint Helena": "Saint Helena, Ascension and Tristan da Cunha",
}
# german translations
COUNTRY_ALIASES.update({
    "Dänemark": "Denmark",
    "Irland": "Ireland",
    "Belgien": "Belgium",
    "Deutschland": "Germany",
    "Österreich": "Austria",
    "Italien": "Italy",
    "Großbritannien": "United Kingdom",
    "Schweiz": "Switzerland",
    "Tschechien": "Czechia",
    "Litauen": "Lithuania",
    "Estland": "Estonia",
    "Spanien": "Spain",
    "Griechenland": "Greece",
    "Frankreich": "France",
    "Niederlande": "Netherlands",
    "Schweden": "Sweden",
    "Australien": "Australia",
    "Polen": "Poland",
    "Slowenien": "Slovenia",
    "Singapur": "Singapore",
    "Kolumbien": "Colombia",
    "Kenia": "Kenya",
    "Slowakei": "Slovakia",
    "Südafrika": "South Africa",
    "Island": "Iceland",
    "Philippinen": "Philippines",
    "Kroatien": "Croatia",
    "Neuseeland": "New Zealand",
    "Rumänien": "Romania",
    "Finnland": "Finland",
    "Hongkong": "Hong Kong",
    "Brasilien": "Brazil",
    "Norwegen": "Norway",
    "Südkorea": "South Korea",
    "Kanada": "Canada",
    "Mexiko": "Mexico",
    "Indonesien": "Indonesia",
    "Argentinien": "Argentina",
    "Vereinigte Arabische Emirate": "United Arab Emirates",
    "Russland": "Russian Federation",
})


def fix_encoding(text: str) -> str:
    try:
        return text.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def normalize_country_name(country: str) -> str:
    country = fix_encoding(country)

    return COUNTRY_ALIASES.get(country, country)


def country_to_iso2(country_name):
    MANUAL_CODES = {
        "Kosovo": "XK",
    }

    if country_name in MANUAL_CODES:
        return MANUAL_CODES[country_name]

    try:
        return pycountry.countries.lookup(country_name).alpha_2
    except LookupError:
        print(f"Country not found: {country_name}")
        return None


def country_to_iso3(country_name):
    MANUAL_CODES = {
        "Kosovo": "XKX",
    }

    if country_name in MANUAL_CODES:
        return MANUAL_CODES[country_name]

    try:
        return pycountry.countries.lookup(country_name).alpha_3
    except LookupError:
        print(f"Country not found: {country_name}")
        return None