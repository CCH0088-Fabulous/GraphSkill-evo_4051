# 检验开发失败报告的命令行和发布过程。覆盖缺原件、证据被修改、失败不发布以及修复后的同名重试。
"""Check the published recomputation command in a checkout without the external A handoff."""

import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(("target", "error"), [
    ("review-01", "Restore the original development-failure inventory"),
    ("outputs/reproduction/reports/development-failure-analysis/review-01",
     "Restore the original development-failure inventory"),
    ("outputs/reproduction/summary/review-01", "Output must be a direct child"),
])
def test_published_command_checks_destination_and_inputs_before_writing(tmp_path, target, error):
    # 接收临时目录、输出参数和预期错误，执行命令并核对失败原因及没有生成报告目录。
    root = Path(__file__).resolve().parents[1]
    script = Path("outputs/reproduction/summary/development-failure-analysis/generate.py")
    (tmp_path / script.parent).mkdir(parents=True)
    (tmp_path / "pyproject.toml").touch()
    shutil.copyfile(root / script, tmp_path / script)
    result = subprocess.run([sys.executable, str(script), "--output-dir", target], cwd=tmp_path,
                            text=True, capture_output=True)
    assert result.returncode != 0
    assert error in result.stderr
    assert not (tmp_path / "outputs/reproduction/reports").exists()


@pytest.fixture
def synthetic_failure_archive(tmp_path):
    # 在临时目录构造符合 159 行分组的合成证据，返回脚本、来源收据、样本和技能的路径。
    """Keep the 159-row grouping required by the entry point; all evidence files are synthetic."""
    root = Path(__file__).resolve().parents[1]
    base = Path("outputs/reproduction/summary/development-failure-analysis")
    shutil.copytree(root / base, tmp_path / base)
    (tmp_path / "pyproject.toml").touch()
    source = tmp_path / "outputs/reproduction/reports/development-failures/20261205T151133+0800-dee232"
    source.mkdir(parents=True)
    inventory = json.loads((root / base.parent / "development-failures/inventory.json").read_bytes())
    receipts = {}
    for dataset in ("searchqa", "hotpotqa"):
        with (root / base / f"{dataset}-annotated-failures.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            result = {k: row[k] for k in ("id", "question", "predicted_answer", "response")}
            result.update(em=float(row["em"]), f1=float(row["f1"]),
                          gold_answers=json.loads(row["gold_answers"]))
            example = {"id": row["id"], "question": row["question"],
                       "answers": result["gold_answers"], "context": "fixture context"}
            for field, data in (("example", example), ("result", result), ("response", {"text": "fixture"})):
                key = row[f"{field}_path"]
                path = tmp_path / key
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(data), encoding="utf-8")
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if field == "example":
                    receipts[key] = digest
                else:
                    row[f"{field}_sha256"] = digest
            skill = tmp_path / Path(row["predictions_path"]).parent / "skills/fixture.md"
            skill.parent.mkdir(parents=True, exist_ok=True)
            skill.write_bytes(b"## Node Lists\n\n## Task Graphs\n")
            skill_id = hashlib.sha256(skill.read_bytes()).hexdigest()
            row.update(classification="", diagnosis="", skill_id=skill_id)
        path = source / f"{dataset}-development-failures.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            fields = list(rows[0])
            writer = csv.DictWriter(stream, fieldnames=fields[:fields.index("classification_zh")],
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        inventory["output_files"][path.name]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (source / "inventory.json").write_text(json.dumps(inventory))
    receipt = tmp_path / base / "source-sha256.json"
    receipt.write_text(json.dumps({"files": receipts}))
    return tmp_path / base / "generate.py", receipt, tmp_path / next(iter(receipts)), skill


@pytest.mark.parametrize("problem", ["context", "missing_receipt", "late_skill"])
def test_failure_analysis_refuses_bad_evidence_and_can_retry_same_name(
    tmp_path, synthetic_failure_archive, problem,
):
    # 接收合成归档和待模拟的证据问题，验证第一次失败不发布，恢复证据后同名重试可成功。
    script, receipt, example, skill = synthetic_failure_archive
    dest = tmp_path / "outputs/reproduction/reports/development-failure-analysis/retry"
    target = {"context": example, "missing_receipt": receipt, "late_skill": skill}[problem]
    original = target.read_bytes()
    if problem == "context":
        target.write_text(json.dumps({**json.loads(original), "context": "altered evidence"}))
    elif problem == "missing_receipt":
        recorded = json.loads(original)
        del recorded["files"][example.relative_to(tmp_path).as_posix()]
        receipt.write_text(json.dumps(recorded))
    else:
        skill.unlink()

    def run():
        # 在临时仓库调用失败分析生成器，返回含退出码及输出的子进程结果。
        return subprocess.run([sys.executable, str(script), "--output-dir", "retry"], cwd=tmp_path,
                              text=True, capture_output=True)

    failed = run()
    assert failed.returncode != 0
    if problem == "late_skill":
        assert "append_skill_diagnosis.py" in failed.stderr
    else:
        assert "differs from the archived source checksum" in failed.stderr
    assert not dest.exists()
    assert list(dest.parent.iterdir()) == []
    target.write_bytes(original)
    expected_receipt = receipt.read_bytes()
    succeeded = run()
    assert succeeded.returncode == 0, succeeded.stderr
    assert (dest / "inventory.json").is_file() and (dest / "skill-diagnosis.json").is_file()
    assert receipt.read_bytes() == expected_receipt
    assert str(dest) == json.loads(succeeded.stdout.splitlines()[-1])["report"]
    assert run().returncode != 0
