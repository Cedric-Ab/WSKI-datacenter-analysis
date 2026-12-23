from __future__ import annotations

import json
import math
import shutil
import tempfile
import warnings
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from datetime import datetime, timezone
from numbers import Integral, Real
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, TypeGuard, TypedDict

if TYPE_CHECKING:
    import matplotlib.figure
    import pandas
    import plotly.graph_objects

JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]


def json_safe(value: Any) -> JsonValue:
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        numeric_value = float(value)
        return numeric_value if math.isfinite(numeric_value) else None
    return value


class ResultsManifest(TypedDict):
    run_id: str
    artifacts: list[str]


class ResultsWriter(Protocol):
    @property
    def publishes_durable_state(self) -> bool:
        """Whether commit publishes durable state that abort cannot roll back."""
        ...

    def __enter__(self) -> ResultsWriter:
        """Return this writer for use as a context manager."""
        ...

    def __exit__(self, exception_type, exception, traceback) -> bool | None:
        """Commit staged artifacts on success or discard them when the context fails."""
        ...

    def write_dataframe(self, name: str, dataframe: pandas.DataFrame) -> None:
        """Stage or display a DataFrame as a CSV."""
        ...

    def write_json(self, name: str, data: JsonValue) -> None:
        """Stage or display JSON-serializable data."""
        ...

    def write_plotly(self, name: str, figure: plotly.graph_objects.Figure) -> None:
        """Stage or display a Plotly figure as standalone HTML and, when possible, PNG."""
        ...

    def write_matplotlib(self, name: str, figure: matplotlib.figure.Figure) -> None:
        """Stage or display a Matplotlib figure as a PNG."""
        ...

    def commit(self) -> None:
        """Publish the staged results bundle."""
        ...

    def abort(self) -> None:
        """Discard staged artifacts without changing the active results bundle."""
        ...


class FileResultsWriter(ResultsWriter):
    publishes_durable_state: bool = True
    MANIFEST_NAME: str = "manifest.json"
    DEFAULT_OUTPUT_ROOT: Path = Path("_results")

    def __init__(self, output_root: str | Path | None = None) -> None:
        self.output_root: Path = Path(output_root) if output_root is not None else self.DEFAULT_OUTPUT_ROOT
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.run_id: str = self._create_run_id()
        self._staging_dir: Path | None = None
        self._artifacts: list[str] = []
        self._committed: bool = False

    def __enter__(self) -> FileResultsWriter:
        return self

    def __exit__(self, exception_type, exception, traceback) -> bool:
        if exception_type is None:
            if not self._committed:
                self.commit()
        else:
            self.abort()
        return False

    @staticmethod
    def _json_write(path: Path, data: JsonValue) -> None:
        """Write JSON-serializable data to a file."""
        with path.open("w", encoding="utf-8") as output_file:
            json.dump(data, output_file, ensure_ascii=False, indent=2)
            output_file.write("\n")

    @staticmethod
    def _json_load(manifest_path: Path) -> object:
        """Load JSON data from a file."""
        with manifest_path.open("r", encoding="utf-8") as input_file:
            manifest = json.load(input_file)
        return manifest

    def write_dataframe(self, name: str, dataframe: pandas.DataFrame) -> None:
        self._write_artifact(name, ".csv", lambda path: dataframe.to_csv(path, index=False))

    def write_json(self, name: str, data: JsonValue) -> None:
        self._write_artifact(name, ".json", lambda path: self._json_write(path, data))

    def write_plotly(self, name: str, figure: plotly.graph_objects.Figure) -> None:
        html_name = self._validate_filename(name, ".html")
        png_name = Path(html_name).with_suffix(".png").name
        self._write_artifact(
            html_name,
            ".html",
            lambda path: figure.write_html(path, full_html=True, include_plotlyjs=True),
        )
        self._write_artifact(
            png_name,
            ".png",
            lambda path: figure.write_image(path, format="png"),
        )

    def write_matplotlib(self, name: str, figure: matplotlib.figure.Figure) -> None:
        self._write_artifact(
            name,
            ".png",
            lambda path: figure.savefig(path, format="png", bbox_inches="tight"),
        )

    def commit(self) -> None:
        if self._committed:
            raise RuntimeError("This results bundle has already been committed")

        archive_dir = None
        moved_previous_files: list[tuple[Path, Path]] = []
        promoted_files: list[Path] = []
        try:
            self._write_manifest()
            previous_manifest = self._read_previous_manifest()
            self._validate_output_destinations(previous_manifest)
            if previous_manifest:
                archive_dir = self._archive_directory(previous_manifest["run_id"])
                self._archive_previous_bundle(previous_manifest, archive_dir, moved_previous_files)
            self._promote_staged_bundle(promoted_files)
        except Exception:
            self._rollback_commit(archive_dir, moved_previous_files, promoted_files)
            self.abort()
            raise

        self._committed = True
        self._remove_staging_dir()

    def abort(self) -> None:
        if not self._committed and self._staging_dir is not None and self._staging_dir.exists():
            self._remove_staging_dir()

    def _remove_staging_dir(self) -> None:
        if self._staging_dir is not None:
            shutil.rmtree(self._staging_dir, ignore_errors=True)

    def _ensure_staging_dir(self) -> Path:
        if self._staging_dir is None:
            self._staging_dir = Path(tempfile.mkdtemp(prefix=".results-staging-", dir=self.output_root))
        return self._staging_dir

    def _write_manifest(self) -> None:
        # Schema: {"run_id": "<run ID>", "artifacts": ["<managed filename>", ...]}.
        manifest = {"run_id": self.run_id, "artifacts": list(self._artifacts)}
        manifest_path = self._ensure_staging_dir() / self.MANIFEST_NAME
        self._json_write(manifest_path, manifest)

    def _validate_output_destinations(self, previous_manifest: ResultsManifest | None) -> None:
        previous_names = set(previous_manifest["artifacts"]) if previous_manifest else set()
        for artifact in self._artifacts:
            destination = self.output_root / artifact
            if destination.exists() and artifact not in previous_names:
                raise FileExistsError(f"Refusing to replace unmanaged output: {destination}")

    def _archive_previous_bundle(
        self,
        previous_manifest: ResultsManifest,
        archive_dir: Path,
        moved_previous_files: list[tuple[Path, Path]],
    ) -> None:
        archive_dir.mkdir()
        previous_files = [self.MANIFEST_NAME, *previous_manifest["artifacts"]]
        for filename in previous_files:
            source = self.output_root / filename
            archived = archive_dir / filename
            archived.parent.mkdir(parents=True, exist_ok=True)
            source.replace(archived)
            moved_previous_files.append((archived, source))

    def _promote_staged_bundle(self, promoted_files: list[Path]) -> None:
        staging_dir = self._ensure_staging_dir()
        for artifact in self._artifacts:
            source = staging_dir / artifact
            destination = self.output_root / artifact
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.replace(destination)
            promoted_files.append(destination)

        staged_manifest = staging_dir / self.MANIFEST_NAME
        manifest_destination = self.output_root / self.MANIFEST_NAME
        staged_manifest.replace(manifest_destination)
        promoted_files.append(manifest_destination)

    @staticmethod
    def _rollback_commit(
        archive_dir: Path | None,
        moved_previous_files: list[tuple[Path, Path]],
        promoted_files: list[Path],
    ) -> None:
        for promoted in reversed(promoted_files):
            if promoted.exists():
                promoted.unlink()
        for archived, original in reversed(moved_previous_files):
            if archived.exists():
                archived.replace(original)
        if archive_dir is not None and archive_dir.exists() and not any(archive_dir.iterdir()):
            archive_dir.rmdir()

    def _prepare_artifact(self, name: str, extension: str) -> Path:
        if self._committed:
            raise RuntimeError("Cannot add artifacts after committing a results bundle")
        filename = self._validate_filename(name, extension)
        if filename.casefold() == self.MANIFEST_NAME.casefold():
            raise ValueError(f"{self.MANIFEST_NAME} is reserved for the bundle manifest")
        if any(filename.casefold() == artifact.casefold() for artifact in self._artifacts):
            raise ValueError(f"Duplicate artifact name: {filename}")
        return self._ensure_staging_dir() / filename

    def _write_artifact(
        self, name: str, extension: str,
        write: Callable[[Path], Any],
    ) -> None:
        path = self._prepare_artifact(name, extension)
        try:
            write(path)
        except Exception:
            if path.exists():
                path.unlink()
            raise
        self._artifacts.append(path.name)

    @staticmethod
    def _validate_filename(name: object, extension: str) -> str:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Artifact names must be non-empty strings")
        filename = name.strip()
        if (
                not FileResultsWriter._is_safe_path_component(filename)
                or "\\" in filename
                or filename.endswith((".", " "))
        ):
            raise ValueError("Artifacts must be written directly in the output root")
        suffix = Path(filename).suffix.casefold()
        if suffix in {".csv", ".json", ".html", ".png"}:
            if suffix.casefold() != extension:
                raise ValueError(f"Artifact name must use the {extension} extension: {filename}")
            return filename
        return f"{filename}{extension}"

    @staticmethod
    def _is_safe_path_component(value: object) -> bool:
        return (
                isinstance(value, str)
                and bool(value)
                and value not in {".", ".."}
                and Path(value).name == value
                and not Path(value).drive
                and not any(character in value for character in '<>:"|?*')
        )

    @classmethod
    def _is_safe_relative_artifact_path(cls, value: object) -> bool:
        if not isinstance(value, str) or not value:
            return False
        path = PurePosixPath(value)
        return (
                not path.is_absolute()
                and bool(path.parts)
                and path.as_posix() == value
                and all(
            cls._is_safe_path_component(part) and not part.endswith((".", " "))
                for part in path.parts
        )
        )

    @classmethod
    def _is_valid_run_id(cls, run_id: object) -> TypeGuard[str]:
        return cls._is_safe_path_component(run_id)

    @classmethod
    def _is_valid_artifact_name(cls, artifact: object) -> TypeGuard[str]:
        return cls._is_safe_relative_artifact_path(artifact)

    def _is_managed_artifact_file(self, artifact: str) -> bool:
        return (self.output_root / artifact).is_file()

    def _read_previous_manifest(self) -> ResultsManifest | None:
        manifest_path = self.output_root / self.MANIFEST_NAME
        if not manifest_path.exists():
            return None
        manifest_data = self._json_load(manifest_path)

        if not isinstance(manifest_data, dict):
            raise ValueError("The active results manifest must contain a JSON object")
        run_id = manifest_data.get("run_id")
        artifacts_data = manifest_data.get("artifacts")
        if not self._is_valid_run_id(run_id):
            raise ValueError("The active results manifest has an invalid run_id")
        if not isinstance(artifacts_data, list):
            raise ValueError("The active results manifest must list its managed artifacts")

        artifacts: list[str] = []
        for artifact in artifacts_data:
            if not self._is_valid_artifact_name(artifact):
                raise ValueError("The active results manifest contains an invalid artifact name")
            if artifact.casefold() == self.MANIFEST_NAME.casefold():
                raise ValueError("The active results manifest cannot list itself as an artifact")
            if not self._is_managed_artifact_file(artifact):
                raise FileNotFoundError(f"Managed artifact is missing: {self.output_root / artifact}")
            artifacts.append(artifact)
        if len({artifact.casefold() for artifact in artifacts}) != len(artifacts):
            raise ValueError("The active results manifest contains duplicate artifact names")
        return {"run_id": run_id, "artifacts": artifacts}

    def _archive_directory(self, run_id: str) -> Path:
        archive_dir = self.output_root / run_id
        if not archive_dir.exists():
            return archive_dir
        suffix = 1
        while (self.output_root / f"{run_id}-{suffix}").exists():
            suffix += 1
        return self.output_root / f"{run_id}-{suffix}"

    def _create_run_id(self) -> str:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_id = timestamp
        suffix = 1
        while (self.output_root / run_id).exists():
            run_id = f"{timestamp}-{suffix}"
            suffix += 1
        return run_id


class NameReportingResultsWriter(ResultsWriter):
    """Display the exact artifact names supplied to this writer."""

    publishes_durable_state: bool = False

    def __init__(self) -> None:
        self._names: list[str] = []
        self._committed = False

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._names)

    def __enter__(self) -> NameReportingResultsWriter:
        return self

    def __exit__(self, exception_type, exception, traceback) -> bool:
        if exception_type is None:
            self.commit()
        else:
            self.abort()
        return False

    def write_dataframe(self, name: str, dataframe: pandas.DataFrame) -> None:
        self._names.append(name)

    def write_json(self, name: str, data: JsonValue) -> None:
        self._names.append(name)

    def write_plotly(self, name: str, figure: plotly.graph_objects.Figure) -> None:
        self._names.append(name)

    def write_matplotlib(self, name: str, figure: matplotlib.figure.Figure) -> None:
        self._names.append(name)

    def commit(self) -> None:
        if self._committed:
            return
        for name in self._names:
            print(name)
        self._committed = True

    def abort(self) -> None:
        if not self._committed:
            self._names.clear()


class InteractiveResultsWriter(ResultsWriter):
    """Display results interactively."""
    publishes_durable_state: bool = False
    DIVIDER_THICK = "=" * 80
    DIVIDER_THIN = "-" * 80
    MAX_DISPLAY_ROWS = 10

    def __enter__(self) -> InteractiveResultsWriter:
        return self

    def __exit__(self, exception_type, exception, traceback) -> bool:
        return False

    @staticmethod
    def _print_section(name: str, content: str) -> None:
        group, separator, artifact_name = name.partition(".")
        title_parts = (group, artifact_name) if separator else (name,)
        title = "\n".join(part.replace("_", " ").upper() for part in title_parts)
        print(
            f"{InteractiveResultsWriter.DIVIDER_THICK}\n{title}\n{InteractiveResultsWriter.DIVIDER_THIN}\n{content}\n",
        )

    def write_dataframe(self, name: str, dataframe: pandas.DataFrame) -> None:
        displayed_dataframe = dataframe.head(self.MAX_DISPLAY_ROWS)
        content = displayed_dataframe.to_string(index=False)
        omitted_rows = len(dataframe) - len(displayed_dataframe)
        if omitted_rows:
            content += f"\n... {omitted_rows} additional rows not shown"
        self._print_section(name, content)

    def write_json(self, name: str, data: JsonValue) -> None:
        self._print_section(name, json.dumps(data, ensure_ascii=False, indent=2))

    def write_plotly(self, name: str, figure: plotly.graph_objects.Figure) -> None:
        if "." in name:
            self._print_section(name, "Interactive plot")
        figure.show()

    def write_matplotlib(self, name: str, figure: matplotlib.figure.Figure) -> None:
        from matplotlib import pyplot

        self._print_section(name, "Interactive plot")
        figure.show()
        pyplot.show(block=True)

    def commit(self) -> None:
        pass

    def abort(self) -> None:
        pass


class CompositeResultsWriter(ResultsWriter):
    """Forward result output and lifecycle operations to multiple writers."""

    def __init__(self, writers: Iterable[ResultsWriter]) -> None:
        self.writers = tuple(writers)
        if not self.writers:
            raise ValueError("A composite results writer requires at least one writer")
        if sum(getattr(writer, "publishes_durable_state", True) for writer in self.writers) > 1:
            raise ValueError("A composite results writer supports at most one writer that publishes durable state")
        self._active_writers = self.writers
        self._exit_stack: ExitStack | None = None

    @property
    def publishes_durable_state(self) -> bool:
        return any(getattr(writer, "publishes_durable_state", True) for writer in self.writers)

    def __enter__(self) -> CompositeResultsWriter:
        if self._exit_stack is not None:
            raise RuntimeError("This composite results writer is already active")
        exit_stack = ExitStack()
        try:
            reporting_writers = tuple(
                exit_stack.enter_context(writer) for writer in self.writers if not writer.publishes_durable_state
            )
            durable_writers = tuple(
                exit_stack.enter_context(writer) for writer in self.writers if writer.publishes_durable_state
            )
            self._active_writers = durable_writers + reporting_writers
        except BaseException as exception:
            exit_stack.__exit__(type(exception), exception, exception.__traceback__)
            self._active_writers = self.writers
            raise
        self._exit_stack = exit_stack
        return self

    def __exit__(self, exception_type, exception, traceback) -> bool:
        if self._exit_stack is None:
            return False
        exit_stack = self._exit_stack
        self._exit_stack = None
        try:
            return exit_stack.__exit__(exception_type, exception, traceback)
        finally:
            self._active_writers = self.writers

    def write_dataframe(self, name: str, dataframe: pandas.DataFrame) -> None:
        for writer in self._active_writers:
            writer.write_dataframe(name, dataframe)

    def write_json(self, name: str, data: JsonValue) -> None:
        for writer in self._active_writers:
            writer.write_json(name, data)

    def write_plotly(self, name: str, figure: plotly.graph_objects.Figure) -> None:
        for writer in self._active_writers:
            writer.write_plotly(name, figure)

    def write_matplotlib(self, name: str, figure: matplotlib.figure.Figure) -> None:
        for writer in self._active_writers:
            writer.write_matplotlib(name, figure)

    def commit(self) -> None:
        for writer in [w for w in self._active_writers if w.publishes_durable_state]:
            writer.commit()
        for writer in [w for w in self._active_writers if not w.publishes_durable_state]:
            writer.commit()

    def abort(self) -> None:
        for writer in reversed(self._active_writers):
            writer.abort()
