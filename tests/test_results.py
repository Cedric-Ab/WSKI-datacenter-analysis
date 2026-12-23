import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from shared_utils.results import (
    CompositeResultsWriter,
    FileResultsWriter,
    NameReportingResultsWriter,
    json_safe,
)


class _DataFrameStub:
    def __init__(self, content):
        self.content = content
        self.index_argument = None

    def to_csv(self, path, index=False):
        self.index_argument = index
        path.write_text(self.content, encoding="utf-8")


class _PlotlyFigureStub:
    def __init__(self):
        self.full_html = None
        self.include_plotlyjs = None
        self.image_format = None
        self.image_error = None

    def write_html(self, path, full_html, include_plotlyjs):
        self.full_html = full_html
        self.include_plotlyjs = include_plotlyjs
        path.write_text(
            "<html><script>plotly.min.js</script><script>Plotly.newPlot()</script></html>",
            encoding="utf-8",
        )

    def write_image(self, path, format):
        self.image_format = format
        if self.image_error is not None:
            raise self.image_error
        path.write_bytes(b"\x89PNG\r\n\x1a\nresults-writer-test")


class _MatplotlibFigureStub:
    def __init__(self):
        self.format = None
        self.bbox_inches = None

    def savefig(self, path, format, bbox_inches):
        self.format = format
        self.bbox_inches = bbox_inches
        path.write_bytes(b"\x89PNG\r\n\x1a\nresults-writer-test")


class FileResultsWriterTests(unittest.TestCase):
    def test_json_safe_converts_non_finite_numbers_in_nested_payloads(self):
        self.assertEqual(
            json_safe({"values": [float("nan"), float("inf"), 2]}),
            {"values": [None, None, 2]},
        )

    def test_default_output_root_is_visible_results_directory(self):
        self.assertEqual(FileResultsWriter.DEFAULT_OUTPUT_ROOT, Path("_results"))

    def test_defers_staging_directory_creation_until_first_artifact(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "results"
            writer = FileResultsWriter(output_root)

            self.assertEqual(list(output_root.glob(".results-staging-*")), [])

            writer.write_json("report", {"count": 1})
            self.assertEqual(len(list(output_root.glob(".results-staging-*"))), 1)

            writer.abort()
            self.assertEqual(list(output_root.glob(".results-staging-*")), [])

    def test_writes_supported_artifacts_and_manifest_to_custom_root(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "exports"
            writer = FileResultsWriter(output_root)
            table = _DataFrameStub("country,value\nA,1\nB,2\n")
            plot = _PlotlyFigureStub()
            matplotlib_figure = _MatplotlibFigureStub()
            csv_path = output_root / "table.csv"
            json_path = output_root / "report.json"
            html_path = output_root / "map.html"
            plotly_png_path = output_root / "map.png"
            png_path = output_root / "analysis.png"

            self.assertIsNone(writer.write_dataframe("table", table))
            self.assertIsNone(writer.write_json("report", {"count": 2, "excluded": ["C"]}))
            self.assertIsNone(writer.write_plotly("map", plot))
            self.assertIsNone(writer.write_matplotlib("analysis", matplotlib_figure))

            self.assertFalse(csv_path.exists())
            self.assertIsNone(writer.commit())

            self.assertEqual(csv_path.read_text(encoding="utf-8"), table.content)
            with json_path.open(encoding="utf-8") as report_file:
                self.assertEqual(json.load(report_file), {"count": 2, "excluded": ["C"]})
            self.assertIn("Plotly.newPlot", html_path.read_text(encoding="utf-8"))
            self.assertIn("plotly.min.js", html_path.read_text(encoding="utf-8").lower())
            self.assertEqual(plotly_png_path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(png_path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertFalse(table.index_argument)
            self.assertTrue(plot.full_html)
            self.assertTrue(plot.include_plotlyjs)
            self.assertEqual(plot.image_format, "png")
            self.assertEqual(matplotlib_figure.format, "png")

            manifest = json.loads((output_root / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["run_id"], writer.run_id)
            self.assertEqual(
                manifest["artifacts"],
                ["table.csv", "report.json", "map.html", "map.png", "analysis.png"],
            )


    def test_archives_previous_bundle_and_preserves_unmanaged_files_and_archives(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "results"
            first_writer = FileResultsWriter(output_root)
            first_writer.write_dataframe("old-table", _DataFrameStub("value\n1\n"))
            first_writer.write_json("old-report", {"run": "old"})
            first_writer.commit()
            first_run_id = first_writer.run_id

            unrelated_file = output_root / "notes.txt"
            unrelated_file.write_text("keep", encoding="utf-8")
            existing_archive = output_root / "older-run"
            existing_archive.mkdir()
            archive_marker = existing_archive / "keep.txt"
            archive_marker.write_text("archive stays", encoding="utf-8")

            second_writer = FileResultsWriter(output_root)
            second_writer.write_dataframe("new-table", _DataFrameStub("value\n2\n"))
            second_writer.commit()

            archived_run = output_root / first_run_id
            self.assertTrue((archived_run / "manifest.json").is_file())
            self.assertTrue((archived_run / "old-table.csv").is_file())
            self.assertTrue((archived_run / "old-report.json").is_file())
            self.assertFalse((output_root / "old-table.csv").exists())
            self.assertEqual((output_root / "new-table.csv").read_text(encoding="utf-8"), "value\n2\n")
            self.assertEqual(unrelated_file.read_text(encoding="utf-8"), "keep")
            self.assertEqual(archive_marker.read_text(encoding="utf-8"), "archive stays")

    def test_replaces_and_archives_existing_managed_artifact(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "results"
            first_writer = FileResultsWriter(output_root)
            first_writer.write_json("report", {"version": 1})
            first_writer.commit()

            second_writer = FileResultsWriter(output_root)
            second_writer.write_json("report", {"version": 2})
            second_writer.commit()

            archived_run = output_root / first_writer.run_id
            self.assertEqual(
                json.loads((output_root / "report.json").read_text(encoding="utf-8")),
                {"version": 2},
            )
            self.assertEqual(
                json.loads((archived_run / "report.json").read_text(encoding="utf-8")),
                {"version": 1},
            )
            self.assertEqual(
                json.loads((output_root / "manifest.json").read_text(encoding="utf-8")),
                {"run_id": second_writer.run_id, "artifacts": ["report.json"]},
            )
            self.assertEqual(
                json.loads((archived_run / "manifest.json").read_text(encoding="utf-8")),
                {"run_id": first_writer.run_id, "artifacts": ["report.json"]},
            )

    def test_refuses_to_replace_unmanaged_output(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "results"
            output_root.mkdir()
            unmanaged_file = output_root / "report.json"
            unmanaged_file.write_text("keep unmanaged content", encoding="utf-8")
            writer = FileResultsWriter(output_root)
            writer.write_json("report", {"version": 1})

            with self.assertRaisesRegex(FileExistsError, "unmanaged output"):
                writer.commit()

            self.assertEqual(
                unmanaged_file.read_text(encoding="utf-8"),
                "keep unmanaged content",
            )
            self.assertFalse((output_root / "manifest.json").exists())
            self.assertEqual(list(output_root.glob("*/manifest.json")), [])
            self.assertFalse(writer._staging_dir.exists())

    def test_plotly_image_failure_raises_and_aborts_bundle(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "results"
            plot = _PlotlyFigureStub()
            plot.image_error = RuntimeError("image export failed")

            with self.assertRaisesRegex(RuntimeError, "image export failed"):
                with FileResultsWriter(output_root) as writer:
                    writer.write_plotly("map", plot)

            self.assertFalse((output_root / "map.html").exists())
            self.assertFalse((output_root / "map.png").exists())
            self.assertFalse((output_root / "manifest.json").exists())
            self.assertEqual(list(output_root.glob(".results-staging-*")), [])

    def test_aborted_bundle_does_not_change_the_active_results(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "results"
            first_writer = FileResultsWriter(output_root)
            first_writer.write_json("report", {"version": 1})
            first_writer.commit()
            active_manifest = (output_root / "manifest.json").read_text(encoding="utf-8")

            with self.assertRaises(RuntimeError):
                with FileResultsWriter(output_root) as writer:
                    writer.write_json("report", {"version": 2})
                    raise RuntimeError("generation failed")

            self.assertEqual((output_root / "manifest.json").read_text(encoding="utf-8"), active_manifest)
            self.assertEqual(json.loads((output_root / "report.json").read_text(encoding="utf-8")), {"version": 1})
            self.assertEqual(list(output_root.glob("*/manifest.json")), [])

    def test_commit_failure_during_archiving_restores_active_bundle(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "results"
            first_writer = FileResultsWriter(output_root)
            first_writer.write_json("report", {"version": 1})
            first_writer.commit()
            active_manifest = (output_root / "manifest.json").read_text(encoding="utf-8")

            second_writer = FileResultsWriter(output_root)
            second_writer.write_json("report", {"version": 2})

            def fail_after_archiving_manifest(previous_manifest, archive_dir, moved_previous_files):
                archive_dir.mkdir()
                source = output_root / FileResultsWriter.MANIFEST_NAME
                archived = archive_dir / FileResultsWriter.MANIFEST_NAME
                source.replace(archived)
                moved_previous_files.append((archived, source))
                raise OSError("archive failed")

            with patch.object(
                second_writer,
                "_archive_previous_bundle",
                side_effect=fail_after_archiving_manifest,
            ):
                with self.assertRaisesRegex(OSError, "archive failed"):
                    second_writer.commit()

            self.assertEqual((output_root / "manifest.json").read_text(encoding="utf-8"), active_manifest)
            self.assertEqual(json.loads((output_root / "report.json").read_text(encoding="utf-8")), {"version": 1})
            self.assertEqual(list(output_root.glob("*/manifest.json")), [])
            self.assertFalse(second_writer._staging_dir.exists())

    def test_commit_failure_during_promotion_restores_active_bundle(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "results"
            first_writer = FileResultsWriter(output_root)
            first_writer.write_json("report", {"version": 1})
            first_writer.commit()
            active_manifest = (output_root / "manifest.json").read_text(encoding="utf-8")

            second_writer = FileResultsWriter(output_root)
            second_writer.write_json("new-report", {"version": 2})

            def fail_after_promoting_first_artifact(promoted_files):
                source = second_writer._staging_dir / second_writer._artifacts[0]
                destination = output_root / source.name
                source.replace(destination)
                promoted_files.append(destination)
                raise OSError("promotion failed")

            with patch.object(
                second_writer,
                "_promote_staged_bundle",
                side_effect=fail_after_promoting_first_artifact,
            ):
                with self.assertRaisesRegex(OSError, "promotion failed"):
                    second_writer.commit()

            self.assertEqual((output_root / "manifest.json").read_text(encoding="utf-8"), active_manifest)
            self.assertEqual(json.loads((output_root / "report.json").read_text(encoding="utf-8")), {"version": 1})
            self.assertFalse((output_root / "new-report.json").exists())
            self.assertEqual(list(output_root.glob("*/manifest.json")), [])
            self.assertFalse(second_writer._staging_dir.exists())

    def test_accepts_dotted_group_names_and_rejects_paths_or_conflicting_names(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "results"
            writer = FileResultsWriter(output_root)
            table = _DataFrameStub("value\n1\n")

            writer.write_dataframe("datacenters.table.csv", table)
            with self.assertRaises(ValueError):
                writer.write_dataframe("../outside.csv", table)
            with self.assertRaises(ValueError):
                writer.write_dataframe("datacenters/../outside.csv", table)
            with self.assertRaises(ValueError):
                writer.write_dataframe("datacenters\\table.csv", table)
            with self.assertRaises(ValueError):
                writer.write_dataframe("DATACENTERS.TABLE.csv", table)
            with self.assertRaises(ValueError):
                writer.write_json("manifest.json", {})
            writer.commit()

            self.assertTrue((output_root / "datacenters.table.csv").is_file())
            manifest = json.loads((output_root / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["artifacts"], ["datacenters.table.csv"])

    def test_rejects_invalid_previous_manifest_paths_and_missing_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "results"
            writer = FileResultsWriter(output_root)
            manifest_path = output_root / "manifest.json"
            invalid_manifests = [
                ({"run_id": "../outside", "artifacts": []}, ValueError),
                ({"run_id": "run-id", "artifacts": ["../outside.csv"]}, ValueError),
                ({"run_id": "run-id", "artifacts": ["missing.csv"]}, FileNotFoundError),
            ]

            for manifest, expected_exception in invalid_manifests:
                with self.subTest(manifest=manifest):
                    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                    with self.assertRaises(expected_exception):
                        writer._read_previous_manifest()

            writer.abort()


class NameReportingResultsWriterTests(unittest.TestCase):
    def test_collects_names_and_prints_them_only_on_commit(self):
        writer = NameReportingResultsWriter()
        dataframe = _DataFrameStub("country,value\nA,1\n")
        plotly_figure = _PlotlyFigureStub()
        matplotlib_figure = _MatplotlibFigureStub()
        output = io.StringIO()
        expected_names = (
            "source_data",
            "datacenters.univariate_analysis",
            "datacenter_choropleth",
            "datacenters_vs_gdp.bivariate_analysis",
            "datacenters_vs_gdp.bivariate_analysis",
        )

        with redirect_stdout(output):
            writer.write_dataframe(expected_names[0], dataframe)
            writer.write_json(expected_names[1], {"count": 1})
            writer.write_plotly(expected_names[2], plotly_figure)
            writer.write_json(expected_names[3], {"slope": 1})
            writer.write_matplotlib(expected_names[4], matplotlib_figure)

            self.assertEqual(output.getvalue(), "")
            writer.commit()
            writer.commit()

        self.assertEqual(writer.names, expected_names)
        self.assertEqual(output.getvalue(), "".join(f"{name}\n" for name in expected_names))

    def test_context_aborts_without_reporting_names(self):
        writer = NameReportingResultsWriter()
        output = io.StringIO()

        with redirect_stdout(output), self.assertRaisesRegex(RuntimeError, "failed"):
            with writer as results:
                results.write_json("report", {"count": 1})
                raise RuntimeError("run failed")

        self.assertEqual(writer.names, ())
        self.assertEqual(output.getvalue(), "")

    def test_does_not_report_names_for_aborted_run(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            name_writer = NameReportingResultsWriter()
            writer = CompositeResultsWriter((
                name_writer,
                FileResultsWriter(Path(temporary_directory) / "results"),
            ))
            output = io.StringIO()

            with redirect_stdout(output), self.assertRaisesRegex(RuntimeError, "failed"):
                with writer as results:
                    results.write_json("report", {"count": 1})
                    raise RuntimeError("run failed")

            self.assertEqual(name_writer.names, ())
            self.assertEqual(output.getvalue(), "")

    def test_does_not_report_names_when_file_commit_fails(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "results"
            output_root.mkdir()
            unmanaged_file = output_root / "report.json"
            unmanaged_file.write_text("unmanaged", encoding="utf-8")
            name_writer = NameReportingResultsWriter()
            writer = CompositeResultsWriter((name_writer, FileResultsWriter(output_root)))
            output = io.StringIO()

            with redirect_stdout(output), self.assertRaisesRegex(FileExistsError, "unmanaged output"):
                with writer as results:
                    results.write_json("report", {"count": 1})

            self.assertEqual(name_writer.names, ())
            self.assertEqual(output.getvalue(), "")
            self.assertEqual(unmanaged_file.read_text(encoding="utf-8"), "unmanaged")

    def test_composite_commits_file_results_before_reporting_names(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "results"
            name_writer = NameReportingResultsWriter()
            writer = CompositeResultsWriter((name_writer, FileResultsWriter(output_root)))
            output = io.StringIO()

            with redirect_stdout(output):
                writer.write_json("report", {"count": 1})
                writer.commit()

            self.assertTrue((output_root / "manifest.json").is_file())
            self.assertEqual(output.getvalue(), "report\n")
            self.assertEqual(name_writer.names, ("report",))


if __name__ == "__main__":
    unittest.main()