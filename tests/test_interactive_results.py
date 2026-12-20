import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from shared_utils.results import InteractiveResultsWriter


class _DataFrameStub:
    def __init__(self, rows):
        self.rows = rows
        self.index_argument = None
        self.head_argument = None

    def __len__(self):
        return len(self.rows)

    def head(self, row_count):
        self.head_argument = row_count
        return _DataFrameStub(self.rows[:row_count])

    def to_string(self, index):
        self.index_argument = index
        rows = "\n".join(f"{country}        {count}" for country, count in self.rows)
        return f"country  count\n{rows}"


class _FigureStub:
    def __init__(self):
        self.shown = False

    def show(self):
        self.shown = True


class InteractiveResultsWriterTests(unittest.TestCase):
    def test_prints_dataframes_and_json_to_console_without_writing_files(self):
        writer = InteractiveResultsWriter()
        dataframe = _DataFrameStub([("A", 1)])
        output = io.StringIO()

        with redirect_stdout(output):
            with writer as results:
                dataframe_path = results.write_dataframe("table", dataframe)
                json_path = results.write_json("report", {"count": 1, "country": "Åland"})

        self.assertEqual(
            output.getvalue(),
            f'{writer.DIVIDER_THICK}\nTABLE\n{writer.DIVIDER_THIN}\n'
            'country  count\nA        1\n\n'
            f'{writer.DIVIDER_THICK}\nREPORT\n{writer.DIVIDER_THIN}\n'
            '{\n  "count": 1,\n  "country": "Åland"\n}\n\n',
        )
        self.assertFalse(dataframe.index_argument)
        self.assertEqual(dataframe.head_argument, writer.MAX_DISPLAY_ROWS)
        self.assertEqual(dataframe_path, Path("table.csv"))
        self.assertEqual(json_path, Path("report.json"))
        self.assertFalse(dataframe_path.exists())
        self.assertFalse(json_path.exists())
        self.assertEqual(writer.commit(), Path("."))

    def test_truncates_tables_after_the_display_row_limit(self):
        writer = InteractiveResultsWriter()
        dataframe = _DataFrameStub([(f"Country {row}", row) for row in range(12)])
        output = io.StringIO()

        with redirect_stdout(output):
            writer.write_dataframe("table", dataframe)

        printed = output.getvalue()
        self.assertIn("Country 9", printed)
        self.assertNotIn("Country 10", printed)
        self.assertNotIn("Country 11", printed)
        self.assertIn("... 2 additional rows not shown.", printed)
        self.assertEqual(dataframe.head_argument, writer.MAX_DISPLAY_ROWS)

    def test_displays_plotly_and_matplotlib_figures_interactively(self):
        writer = InteractiveResultsWriter()
        plotly_figure = _FigureStub()
        matplotlib_figure = _FigureStub()

        plotly_path = writer.write_plotly_html("map", plotly_figure)
        with patch("matplotlib.pyplot.show") as show_matplotlib:
            matplotlib_path = writer.write_matplotlib_png("analysis", matplotlib_figure)

        self.assertTrue(plotly_figure.shown)
        self.assertTrue(matplotlib_figure.shown)
        show_matplotlib.assert_called_once_with(block=True)
        self.assertEqual(plotly_path, Path("map.html"))
        self.assertEqual(matplotlib_path, Path("analysis.png"))
        self.assertFalse(plotly_path.exists())
        self.assertFalse(matplotlib_path.exists())


if __name__ == "__main__":
    unittest.main()