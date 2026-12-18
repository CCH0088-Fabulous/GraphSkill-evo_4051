# 核对问答评估运行的分区、模型身份、输出路径与失败状态，确保分析使用可追溯的记录。
"""Check run labels, path independence, and invalid evaluation conditions."""

import json
from copy import deepcopy

import httpx
import pytest

from repro.config import DEFAULTS, PROJECT_ROOT, load_config, resolve_path
from repro.contracts import QAExample
from repro.datasets.manifests import freeze_splits
from repro.experiments.baselines import run_baseline
from repro.inference.client import ChatClient


def config(tmp_path, condition="no_skill"):
    # 接收临时路径和可选条件，返回用于测试单次运行的有效配置。
    return load_config(
        PROJECT_ROOT / "configs/offline.searchqa.yaml",
        [
            f"experiment.condition={condition}",
            f"experiment.output_root={tmp_path.as_posix()}",
        ],
    )


def test_course_run_allows_local_model_path_but_rejects_changed_data_identity(tmp_path, monkeypatch):
    # 替换本地模型路径和数据清单，断言数据身份漂移会使运行预检失败。
    from repro.experiments.context import prepare_run

    source = {"revision": "source-revision", "raw_files": {"train": {"sha256": "raw-hash"}}}
    data = tmp_path / "data"
    item = QAExample("a", "searchqa", "train", "question", "context", ("answer",))
    manifest = freeze_splits("searchqa", {"train": [item]}, data, {"train": 1}, source=source)
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps(manifest), encoding="utf-8")
    cfg = deepcopy(DEFAULTS)
    cfg["data"].update(split_dir=str(data), manifest=str(reference))
    cfg["model"]["local_path"] = "D:/another-machine/model"
    cfg["experiment"]["output_root"] = str(tmp_path / "runs")
    monkeypatch.setattr("repro.experiments.context.capture_model_identity", lambda *args, **kwargs: {})
    monkeypatch.setattr("repro.experiments.context.source_snapshot", lambda: {})
    monkeypatch.setattr("repro.experiments.context.environment_snapshot", lambda **kwargs: {})
    store, client = prepare_run(cfg)
    client.close()
    assert not (store.path / "frozen_protocol.json").exists()

    manifest["source"]["raw_files"]["train"]["sha256"] = "changed-raw-hash"
    (data / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="source checksums"):
        prepare_run(cfg)


def test_baseline_resolves_data_from_project_root_outside_cwd(tmp_path, monkeypatch):
    # 在工作目录和仓库根目录不同的情况下运行基线，检查数据仍按仓库路径解析。
    cfg = config(tmp_path / "runs")
    monkeypatch.chdir(tmp_path)
    run = run_baseline(cfg, offline=True)
    summary = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["n"] == 3
    assert summary["synthetic"]
    assert summary["backend_offline"]
    assert summary["failed_predictions"] == 0


def test_http_backend_does_not_make_synthetic_data_real(tmp_path, monkeypatch):
    # 在合成夹具上模拟 HTTP 模型服务，断言更换请求方式不改变数据的合成身份。
    cfg = config(tmp_path)
    cfg["model"]["backend"] = "transformers"

    def respond(request):
        # 接收本地 HTTP 模拟请求，按访问的端点返回服务或模型回复样例。
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": cfg["model"]["name"]}]})
        if request.url.path == "/health":
            return httpx.Response(200, json={"backend": "transformers", "enable_thinking": False})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "<answer>Paris</answer>"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 3},
            },
        )

    monkeypatch.setattr(
        "repro.experiments.context.ChatClient",
        lambda settings, ledger, seed: ChatClient(
            settings,
            ledger,
            seed=seed,
            transport=httpx.MockTransport(respond),
        ),
    )
    run = run_baseline(cfg)
    summary = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["synthetic"] is True
    assert summary["backend_offline"] is False


@pytest.mark.parametrize("condition", ["no_skill", "initial_skill"])
def test_saved_skill_cannot_be_mislabeled_as_baseline(tmp_path, condition):
    # 传入待测基线条件和不匹配的技能，断言基线入口拒绝错标技能。
    fake_evolved = tmp_path / "evolved.md"
    fake_evolved.write_text("evolved artifact", encoding="utf-8")
    with pytest.raises(ValueError):
        run_baseline(config(tmp_path, condition), saved_skill=fake_evolved, offline=True)


def test_preflight_failure_is_saved_without_fake_predictions(tmp_path, monkeypatch):
    # 模拟服务预检失败，检查备有失败摘要且未生成虚假的预测记录。
    def missing_service(request):
        # 接收模拟服务请求并返回错误响应，使测试能够检查失败状态。
        raise httpx.ConnectError("not running", request=request)

    monkeypatch.setattr(
        "repro.experiments.context.ChatClient",
        lambda settings, ledger, seed: ChatClient(
            settings,
            ledger,
            seed=seed,
            transport=httpx.MockTransport(missing_service),
        ),
    )
    with pytest.raises(RuntimeError, match="Model service is unavailable"):
        run_baseline(config(tmp_path))
    summary = json.loads(next(tmp_path.glob("*/run_summary.json")).read_text(encoding="utf-8"))
    assert summary["status"] == "failed"
    assert summary["saved_predictions"] == 0
    assert summary["usage"]["calls"] == 0


@pytest.mark.parametrize("offline", [False, True])
@pytest.mark.parametrize("relative_output", [False, True])
def test_prepare_run_uses_single_output_root_outside_cwd(
    tmp_path, monkeypatch, offline, relative_output
):
    # 组合离线与相对路径配置，在其他目录启动，检查运行只写入预期的输出根路径。
    from repro.experiments import context
    from repro.inference.offline import OfflineClient

    cfg = config(tmp_path)
    cfg["data"]["split_dir"] = str(PROJECT_ROOT / "tests/fixtures/searchqa")
    configured_root = "central-results" if relative_output else str(tmp_path / "central-results")
    cfg["experiment"]["output_root"] = configured_root
    working_directory = tmp_path / "elsewhere"
    working_directory.mkdir()
    monkeypatch.chdir(working_directory)
    monkeypatch.setattr(context, "resolve_path", lambda path: resolve_path(path, root=tmp_path))
    monkeypatch.setattr(context, "capture_model_identity", lambda *args, **kwargs: {})
    monkeypatch.setattr(context, "source_snapshot", lambda: {})
    monkeypatch.setattr(context, "environment_snapshot", lambda **kwargs: {})
    monkeypatch.setattr(context, "ChatClient", lambda settings, ledger, seed: OfflineClient(ledger))

    store, client = context.prepare_run(cfg, offline=offline)
    client.close()
    expected_root = tmp_path / "central-results" / "offline" if offline else tmp_path / "central-results"
    assert store.path.parent == expected_root
    assert cfg["experiment"]["output_root"] == configured_root
    assert not (working_directory / "central-results").exists()
