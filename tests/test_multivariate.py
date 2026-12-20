from unittest.mock import patch
import unittest

import pandas as pd
from pandas.testing import assert_frame_equal

from data_analysis import multivariate


class MultivariateAnalysisTests(unittest.TestCase):
    def test_run_plots_selected_columns_and_displays_chart(self):
        data = pd.DataFrame({"x": [1, 2], "y": [3, 4], "ignored": [5, 6]})
        columns = ["x", "y"]
        analysis = multivariate.MultivariateAnalysis(data, columns)

        with patch("seaborn.pairplot") as pairplot, \
                patch.object(multivariate.plt, "show") as show:
            result = analysis.run()

        self.assertIsNone(result)
        assert_frame_equal(pairplot.call_args.args[0], data[columns])
        show.assert_called_once_with()

    def test_pairplot_function_remains_compatible(self):
        data = pd.DataFrame({"x": [1], "y": [2]})

        with patch.object(
            multivariate.MultivariateAnalysis,
            "run",
            return_value=None,
        ) as run:
            result = multivariate.pairplot(data, ["x", "y"])

        self.assertIsNone(result)
        run.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()