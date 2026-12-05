"""The development audit uses the configured result root and explicit frozen inputs."""

import json

import pytest

from repro.config import PROJECT_ROOT
from scripts import audit_development as entrypoint


@pytest.mark.parametrize("explicit_roots", [False, True])
def test_audit_cli_derives_configured_root_and_keeps_explicit_overrides(
    tmp_path, monkeypatch, capsys, explicit_roots
):
    configured_root = tmp_path / "configured-exploration"
    config_path = tmp_path / "custom.yaml"
    config_path.write_text(
        f"_base_: {(PROJECT_ROOT / 'config.yaml').as_posix()}\n"
        "presets:\n  exploration:\n    experiment:\n"
        f"      output_root: {configured_root.as_posix()}\n",
        encoding="utf-8",
    )
    saved_report = tmp_path / "fixture-audit"
    saved_report.mkdir()
    (saved_report / "audit-results.json").write_text(json.dumps({"status": "passed"}), encoding="utf-8")
    invocations = []

    def dispatch(*arguments):
        invocations.append(arguments)
        return saved_report

    monkeypatch.setattr(entrypoint, "audit_development", dispatch)
    arguments = [
        "audit_development.py",
        "--config",
        str(config_path),
        "--data-root",
        "frozen-data",
        "--source-root",
        "frozen-source",
    ]
    expected_root = configured_root
    expected_report_root = configured_root / "reports/development-audit"
    if explicit_roots:
        expected_root = tmp_path / "explicit-inputs"
        expected_report_root = tmp_path / "explicit-reports"
        arguments.extend(
            [
                "--exploration-root",
                str(expected_root),
                "--report-root",
                str(expected_report_root),
            ]
        )
    monkeypatch.setattr("sys.argv", arguments)

    assert entrypoint.main() == 0

    assert len(invocations) == 1
    actual_root, data_root, source_roots, report_root = invocations[0]
    assert actual_root == expected_root
    assert report_root == expected_report_root
    assert str(data_root) == "frozen-data"
    assert list(map(str, source_roots)) == ["frozen-source"]
    assert json.loads(capsys.readouterr().out)["report"] == str(saved_report)
