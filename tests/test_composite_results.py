import unittest

from shared_utils.results import CompositeResultsWriter


class _RecordingResultsWriter:
    def __init__(self, publishes_durable_state=True):
        self.publishes_durable_state = publishes_durable_state
        self.calls = []

    def __enter__(self):
        self.calls.append(("enter",))
        return self

    def __exit__(self, exception_type, exception, traceback):
        self.calls.append(("exit", exception_type))
        if exception_type is None:
            self.commit()
        else:
            self.abort()
        return False

    def write_dataframe(self, name, dataframe):
        self.calls.append(("write_dataframe", name, dataframe))

    def write_json(self, name, data):
        self.calls.append(("write_json", name, data))

    def write_plotly_html(self, name, figure):
        self.calls.append(("write_plotly_html", name, figure))

    def write_matplotlib_png(self, name, figure):
        self.calls.append(("write_matplotlib_png", name, figure))

    def commit(self):
        self.calls.append(("commit",))

    def abort(self):
        self.calls.append(("abort",))


class CompositeResultsWriterTests(unittest.TestCase):
    def test_forwards_artifact_writes_and_lifecycle_to_all_writers(self):
        first_writer = _RecordingResultsWriter()
        second_writer = _RecordingResultsWriter(publishes_durable_state=False)
        writer = CompositeResultsWriter([first_writer, second_writer])
        self.assertTrue(writer.publishes_durable_state)
        self.assertFalse(hasattr(writer, "output_root"))
        dataframe = object()
        plotly_figure = object()
        matplotlib_figure = object()

        self.assertIsNone(writer.write_dataframe("table", dataframe))
        self.assertIsNone(writer.write_json("report", {"count": 1}))
        self.assertIsNone(writer.write_plotly_html("map", plotly_figure))
        self.assertIsNone(writer.write_matplotlib_png("analysis", matplotlib_figure))
        self.assertIsNone(writer.commit())
        writer.abort()

        self.assertEqual(first_writer.calls, second_writer.calls)
        self.assertEqual(
            [call[0] for call in first_writer.calls],
            [
                "write_dataframe",
                "write_json",
                "write_plotly_html",
                "write_matplotlib_png",
                "commit",
                "abort",
            ],
        )
        self.assertIs(first_writer.calls[0][2], dataframe)
        self.assertIs(first_writer.calls[2][2], plotly_figure)
        self.assertIs(first_writer.calls[3][2], matplotlib_figure)

    def test_context_manager_commits_children_on_success(self):
        first_writer = _RecordingResultsWriter()
        second_writer = _RecordingResultsWriter(publishes_durable_state=False)
        composite = CompositeResultsWriter([first_writer, second_writer])

        with composite as writer:
            self.assertIs(writer, composite)
            writer.write_json("report", {"count": 1})

        self.assertEqual(
            [call[0] for call in first_writer.calls],
            ["enter", "write_json", "exit", "commit"],
        )
        self.assertEqual(
            [call[0] for call in second_writer.calls],
            ["enter", "write_json", "exit", "commit"],
        )

    def test_context_manager_aborts_children_on_exception(self):
        first_writer = _RecordingResultsWriter()
        second_writer = _RecordingResultsWriter(publishes_durable_state=False)
        composite = CompositeResultsWriter([first_writer, second_writer])

        with self.assertRaisesRegex(RuntimeError, "write failed"):
            with composite as writer:
                writer.write_json("report", {"count": 1})
                raise RuntimeError("write failed")

        self.assertEqual(
            [call[0] for call in first_writer.calls],
            ["enter", "write_json", "exit", "abort"],
        )
        self.assertEqual(
            [call[0] for call in second_writer.calls],
            ["enter", "write_json", "exit", "abort"],
        )

    def test_requires_at_least_one_writer(self):
        with self.assertRaisesRegex(ValueError, "at least one writer"):
            CompositeResultsWriter([])

    def test_rejects_multiple_writers_that_publish_durable_state(self):
        with self.assertRaisesRegex(ValueError, "at most one writer that publishes durable state"):
            CompositeResultsWriter([_RecordingResultsWriter(), _RecordingResultsWriter()])

    def test_nested_composite_counts_as_publishing_durable_state(self):
        inner_composite = CompositeResultsWriter([
            _RecordingResultsWriter(),
            _RecordingResultsWriter(publishes_durable_state=False),
        ])

        with self.assertRaisesRegex(ValueError, "at most one writer that publishes durable state"):
            CompositeResultsWriter([inner_composite, _RecordingResultsWriter()])


if __name__ == "__main__":
    unittest.main()