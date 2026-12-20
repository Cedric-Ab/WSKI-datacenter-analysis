from contextlib import redirect_stdout
from io import StringIO
import unittest

from shared_utils.country_codes import (
    country_to_iso2,
    country_to_iso3,
    fix_encoding,
    normalize_country_name,
)


class CountryCodeTests(unittest.TestCase):
    def test_normalizes_source_aliases_and_german_names(self):
        self.assertEqual(normalize_country_name("USA"), "United States")
        self.assertEqual(normalize_country_name("Deutschland"), "Germany")
        self.assertEqual(normalize_country_name("Czech Republic"), "Czechia")

    def test_preserves_names_without_aliases(self):
        self.assertEqual(normalize_country_name("Germany"), "Germany")
        self.assertEqual(normalize_country_name("Unknown place"), "Unknown place")

    def test_fixes_mojibake_and_leaves_valid_unicode_unchanged(self):
        self.assertEqual(fix_encoding("CuraÃ§ao"), "Curaçao")
        self.assertEqual(fix_encoding("Côte d'Ivoire"), "Côte d'Ivoire")

    def test_looks_up_iso2_and_handles_kosovo(self):
        self.assertEqual(country_to_iso2("Germany"), "DE")
        self.assertEqual(country_to_iso2("Kosovo"), "XK")

    def test_looks_up_iso3_and_handles_kosovo(self):
        self.assertEqual(country_to_iso3("Germany"), "DEU")
        self.assertEqual(country_to_iso3("Kosovo"), "XKX")

    def test_unknown_country_returns_none_and_reports_name(self):
        output = StringIO()

        with redirect_stdout(output):
            result = country_to_iso2("Not a real country")

        self.assertIsNone(result)
        self.assertIn("Country not found: Not a real country", output.getvalue())

    def test_unknown_country_returns_none_for_iso3_and_reports_name(self):
        output = StringIO()

        with redirect_stdout(output):
            result = country_to_iso3("Not a real country")

        self.assertIsNone(result)
        self.assertIn("Country not found: Not a real country", output.getvalue())


if __name__ == "__main__":
    unittest.main()