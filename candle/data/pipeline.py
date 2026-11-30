import tarfile
import tempfile
from collections.abc import Callable
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from candle.utility.file import norm_path, is_macos_metadata
from pathlib import Path

__all__ = ["Directory", "Tar", "Cleaner", "SinkDir"]


class PipelineResult:
    def __init__(
        self,
        target_type: type,
        successes: list | None = None,
        failures: list | None = None,
    ):
        self.target_type = target_type
        self.successes = successes if successes is not None else []
        self.failures = failures if failures is not None else []

    @property
    def num_successes(self) -> int:
        return len(self.successes)

    @property
    def num_failures(self) -> int:
        return len(self.failures)

    @property
    def success_rate(self) -> float:
        total = self.num_successes + self.num_failures
        return self.num_successes / total if total else 0.0

    def record(self, item, cleaned, error) -> None:
        if error is not None:
            self.failures.append((item, error))
        elif not isinstance(cleaned, self.target_type):
            self.failures.append(
                (
                    item,
                    TypeError(
                        f"Expected type {self.target_type}, got type {type(cleaned)}"
                    ),
                )
            )
        else:
            self.successes.append(cleaned)

    def __str__(self) -> str:
        return (
            f"PipelineResult("
            f"num_successes={self.num_successes}, "
            f"num_failures={self.num_failures}, "
            f"success_rate={self.success_rate})"
        )


def Directory(
    filter: Callable[[Path], bool] | None = None,
    group: Callable[[Path], str] | None = None,
) -> Callable:
    def wrapped_gather(directory: str | Path, recursive: bool) -> list:
        cwd = norm_path(directory)
        if not cwd.is_dir():
            raise ValueError(f"{directory} must be a directory")

        pattern = "**/*" if recursive else "*"
        if filter is not None:
            files = [
                file for file in cwd.glob(pattern) if (file.is_file() and filter(file))
            ]
        else:
            files = [file for file in cwd.glob(pattern) if file.is_file()]

        # The group function assigns ids to files. To make two files go to the same
        # group, assign the same id to them.
        if group is not None:
            grouped_samples = defaultdict(list)
            for file in files:
                grouped_samples[group(file)].append(file)

            return [member for member in grouped_samples.values()]
        return files

    return wrapped_gather


class _ExtractedGroups(list):
    """Groups of extracted files that keep their temporary directory alive."""

    def __init__(self, groups, tmp_dir: tempfile.TemporaryDirectory):
        super().__init__(groups)
        self._tmp_dir = tmp_dir

    def __getitem__(self, index):
        result = super().__getitem__(index)
        if isinstance(index, slice):
            return _ExtractedGroups(result, self._tmp_dir)
        return result

    def __add__(self, other):
        result = super().__add__(other)
        return _ExtractedGroups(result, self._tmp_dir)

    def __radd__(self, other):
        result = other + list(self)
        return _ExtractedGroups(result, self._tmp_dir)

    def __mul__(self, count):
        return _ExtractedGroups(super().__mul__(count), self._tmp_dir)

    __rmul__ = __mul__

    def copy(self):
        return _ExtractedGroups(self, self._tmp_dir)


def Tar(
    filter: Callable[[tarfile.TarInfo], bool] | None = None,
    group: Callable[[Path], str] | None = None,
) -> Callable:
    def wrapped_filter(member: tarfile.TarInfo) -> bool:
        cond = (not is_macos_metadata(member.name)) and (not member.isdir())
        if filter is not None:
            return cond and filter(member)
        return cond

    def wrapped_gather(tarball: str | Path, recursive: bool = False) -> list:
        path = norm_path(tarball)
        if path.is_dir():
            pattern = "**/*" if recursive else "*"
            tars = [
                file
                for file in path.glob(pattern)
                if file.is_file() and tarfile.is_tarfile(file)
            ]
        else:
            if not tarfile.is_tarfile(path):
                raise ValueError(f"Provided path {tarball} is not a tar ball")
            tars = [path]

        tmp_dir = tempfile.TemporaryDirectory()
        base_dir = Path(tmp_dir.name)

        all_files = []
        for tar in tars:
            with tarfile.open(tar, "r") as tar:
                files = [
                    member
                    for member in tar
                    if (member.isfile() and wrapped_filter(member))
                ]
                tar.extractall(path=base_dir, members=files, filter="data")

            all_files.extend([file for file in base_dir.glob("**/*") if file.is_file()])

        # The group function assigns ids to files. To make two files go to the same
        # group, assign the same id to them.
        if group is not None:
            grouped_samples = defaultdict(list)
            for file in all_files:
                grouped_samples[group(file)].append(file)

            return _ExtractedGroups(grouped_samples.values(), tmp_dir)
        return _ExtractedGroups(all_files, tmp_dir)

    return wrapped_gather


def _clean_one_instance(clean_func: Callable, *args, **kwargs):
    """Run ``clean_func`` on one file, capturing any exception it raises."""
    try:
        return clean_func(*args, **kwargs), None
    except Exception as e:
        return None, e


def Cleaner(clean: Callable, target_type: type, num_workers: int = 0) -> Callable:
    def wrapped_clean(groups: list) -> PipelineResult:
        result = PipelineResult(target_type)

        if num_workers > 1:
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                results = executor.map(
                    partial(_clean_one_instance, clean),
                    groups,
                )

                for group, (cleaned, error) in zip(groups, results):
                    result.record(group, cleaned, error)
        else:
            for group in groups:
                cleaned, error = _clean_one_instance(clean, group)
                result.record(group, cleaned, error)

        return result

    return wrapped_clean


def SinkDir(save: Callable) -> Callable:
    def wrapped_save(
        obj: PipelineResult,
        directory: str | Path,
        instances_per_shard: int | None = None,
    ):
        root = norm_path(directory)
        root.mkdir(parents=True, exist_ok=True)

        shard_index = 0
        written = 0
        total_idx = 0

        if instances_per_shard is not None:
            working_directory = root / f"{shard_index:05d}/"
            working_directory.mkdir(exist_ok=True)
        else:
            working_directory = root

        for instance in obj.successes:
            if (instances_per_shard is not None) and written >= instances_per_shard:
                shard_index += 1
                written = 0

                working_directory = root / f"{shard_index:05d}/"
                working_directory.mkdir()

            save(instance, working_directory / str(f"{total_idx:05d}"))
            written += 1
            total_idx += 1

    return wrapped_save
