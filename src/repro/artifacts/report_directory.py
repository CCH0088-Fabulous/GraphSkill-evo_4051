# 为开发失败和机制报告提供分阶段的发布目录。先在临时位置核验证据，完整后再将结果移动到目标位置。
"""Publish a checked report as a directory, preserving an optional prepared destination."""

import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def _prepared_files(target: Path, allowed: tuple[str, ...]) -> dict[str, bytes] | None:
    # 接收目标目录与允许已有的文件名，返回这些文件的原始字节快照，目录不存在时返回 None。
    if not target.exists():
        return None
    if not allowed or not target.is_dir():
        raise FileExistsError(f"Choose a fresh report directory: {target}")
    files = {}
    for path in target.iterdir():
        if path.name not in allowed or path.is_symlink() or not path.is_file():
            raise FileExistsError(f"Report directory already contains evidence: {path}")
        files[path.name] = path.read_bytes()
    return files


@contextmanager
def staged_report(target: Path, *, prepared_files: tuple[str, ...] = ()) -> Iterator[Path]:
    # 接收发布目标和可复用输入名，提供一个临时报告目录给调用方。
    # 调用方顺利完成时检查目标未被并发改动，再发布报告。
    """Expose the final path only after the builder returns, including its last verification."""
    original = _prepared_files(target, prepared_files)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{target.name}-", dir=target.parent) as temporary:
        work = Path(temporary)
        report = work / "report"
        report.mkdir()
        for name, content in (original or {}).items():
            (report / name).write_bytes(content)
        yield report

        # Serialize the short publish step when two builders chose the same destination.
        lock = target.with_name(f".{target.name}.publishing")
        lock.mkdir()
        try:
            if _prepared_files(target, prepared_files) != original:
                raise FileExistsError(f"Report destination changed during generation: {target}")
            # Keep prepared inputs outside automatic cleanup until publication succeeds.
            backup = work.with_name(f"{work.name}.prepared")
            if original is not None:
                target.rename(backup)
            try:
                report.rename(target)
            except BaseException:
                if original is not None and not target.exists():
                    backup.rename(target)
                raise
            if original is not None:
                shutil.rmtree(backup)
        finally:
            lock.rmdir()
