# 验证报告表 4 与表 5 只有在发布输入和指标值均合法时才会打印。
"""Reject altered evidence before presenting either report table."""

import csv
import hashlib
import shutil

import pytest

from scripts import review_report as report


@pytest.fixture
def published_copy(tmp_path, monkeypatch):
    # 把发布用文件复制到临时目录并重定向脚本路径，返回按文件名索引的路径字典。
    batch = tmp_path / "batch"
    batch.mkdir()
    costs = tmp_path / "research-summary"
    costs.mkdir()
    paths = {}
    for name in report.DIGESTS:
        directory = report.SUMMARY / "research-summary" if name.startswith("development-") else report.BATCH
        src = directory / name
        paths[name] = (costs if name.startswith("development-") else batch) / name
        shutil.copyfile(src, paths[name])
    monkeypatch.setattr(report, "SUMMARY", tmp_path)
    monkeypatch.setattr(report, "BATCH", batch)
    return paths


@pytest.mark.parametrize("name", report.DIGESTS)
def test_rejects_any_changed_published_input(published_copy, capsys, name):
    # 接收输入副本和文件名，改动目标字节，断言摘要校验失败且未打印表格。
    with published_copy[name].open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        report.main()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(("name", "field", "value"), [
    ("paired-by-question.csv", "combined_f1", "3.5"),
    ("paired-by-question.csv", "original_f1", "nan"),
    ("paired-by-question.csv", "original_em", ".5"),
    ("run-accounting.csv", "completion_tokens", "-1"),
    ("development-cost-by-run.csv", "calls", "-1"),
])
def test_invalid_values_fail_even_with_matching_digest(
    published_copy, monkeypatch, capsys, name, field, value,
):
    # 接收字段和值，构造指纹匹配但指标或计数无效的记录，断言复算仍失败。
    path = published_copy[name]
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    row = next(row for row in rows
               if row.get("panel", "selector-test") == "selector-test"
               and row.get("selector", "original") == "original"
               and row.get("dataset", "searchqa") == "searchqa")
    row[field] = value
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setitem(report.DIGESTS, name, hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError):
        report.main()
    assert capsys.readouterr().out == ""
