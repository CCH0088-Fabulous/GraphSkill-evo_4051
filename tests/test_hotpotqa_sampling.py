# 测试当前 HotpotQA 分层抽样、缓存来源、说明修订和发布前对照冻结标识的规则。
"""Professor-guided sampling uses difficulty, fixed IDs, and immutable local receipts."""

import json
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as parquet
import pytest

from repro.datasets.hotpotqa_sampling import LEVELS, prepare_stratified_hotpotqa, select_stratified_ids
from repro.datasets.io import load_split
from repro.datasets.manifests import file_sha256, verify_manifest


def _index():
    # 返回便于分层抽样测试的模拟原始题目难度索引。
    return {f"{level}-{number}": level for level in LEVELS for number in range(6)}


def _select(training=None, development=None, **overrides):
    # 接收可替换训练池、开发池与抽样参数，运行分层选择并返回三个分区的标识。
    options = {"train_per_level": 2, "val_per_level": 1, "test_count": 3, "seed": 42, **overrides}
    return select_stratified_ids(
        _index() if training is None else training,
        [f"dev-{number}" for number in range(8)] if development is None else development,
        **options,
    )


def test_stratification_is_disjoint_and_independent_of_source_order():
    # 改变来源记录顺序，断言分层抽样结果固定且三个分区互斥。
    ids = _select()
    assert {split: len(rows) for split, rows in ids.items()} == {"train": 6, "val": 3, "test": 3}
    assert Counter(_index()[identity] for identity in ids["train"]) == dict.fromkeys(LEVELS, 2)
    assert Counter(_index()[identity] for identity in ids["val"]) == dict.fromkeys(LEVELS, 1)
    flattened = [identity for rows in ids.values() for identity in rows]
    assert len(set(flattened)) == len(flattened)
    assert ids == _select(dict(reversed(list(_index().items()))), [f"dev-{n}" for n in reversed(range(8))])
    assert ids != _select(seed=127)


def test_expanding_test_preserves_train_val_and_extends_existing_test_ids():
    # 比较两种测试规模，确认训练验证不变并保留已有的测试题标识。
    """Synthetic ID pools isolate split selection from any model or research outputs."""
    training = {f"{level}-{number}": level for level in LEVELS for number in range(200)}
    development = [f"dev-{number}" for number in range(2000)]
    settings = {"train_per_level": 100, "val_per_level": 50, "seed": 42}
    previous = select_stratified_ids(training, development, test_count=200, **settings)
    expanded = select_stratified_ids(training, development, test_count=1000, **settings)
    assert previous["train"] == expanded["train"]
    assert previous["val"] == expanded["val"]
    assert len(expanded["test"]) == 1000
    assert previous["test"] == expanded["test"][:200]
    assert len(set(expanded["test"])) == 1000
    assert not set(expanded["test"]).intersection(expanded["train"] + expanded["val"])


@pytest.mark.parametrize(
    "training,development,message",
    [
        ({"easy-0": "easy"}, None, "Insufficient"),
        ({"bad": "unknown"}, None, "difficulty"),
        (None, ["dev-0", "dev-0"], "unique"),
        (None, ["easy-0", "dev-0", "dev-1"], "disjoint"),
        (None, ["dev-0"], "Insufficient"),
    ],
)
def test_invalid_source_pools_fail_without_substitution(training, development, message):
    # 传入参数化的异常来源池与预期消息，断言异常题目或数量不足时直接失败。
    with pytest.raises(ValueError, match=message):
        _select(training, development)


def _record(identity, level):
    # 接收原始标识和难度，返回含上下文和参考答案的模拟 HotpotQA 记录。
    return {
        "id": identity, "level": level, "question": "Question?", "answer": "reference-only",
        "context": {"title": ["First", "Second"], "sentences": [["first paragraph"], ["second paragraph"]]},
        "supporting_facts": {"title": ["First"], "sent_id": [0]},
    }


@pytest.fixture
def cached_source(tmp_path):
    # 在临时目录写入模拟 Parquet 分片、下载收据和协议说明，返回供抽样测试复用的缓存资料。
    revision = "a" * 40
    cache = tmp_path / "raw"
    base = cache / "hotpotqa--hotpot_qa" / revision / "distractor"
    base.mkdir(parents=True)
    for split, records in (
        ("train", [_record(identity, level) for identity, level in _index().items()]),
        ("validation", [_record(f"dev-{n}", "hard") for n in range(8)]),
    ):
        path = base / f"{split}-00000-of-00001.parquet"
        parquet.write_table(pa.Table.from_pylist(records), path)
        relative = f"distractor/{path.name}"
        receipt = {
            "url": f"https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/{revision}/{relative}?download=true",
            "bytes": path.stat().st_size, "sha256": file_sha256(path),
        }
        path.with_suffix(path.suffix + ".download.json").write_text(json.dumps(receipt), encoding="utf-8")
    protocol = tmp_path / "professor.md"
    protocol.write_text("Professor sampling guidance", encoding="utf-8")
    return {
        "cache_dir": cache, "hf_revision": revision, "protocol_path": protocol,
        "train_per_level": 2, "val_per_level": 1, "test_count": 3, "seed": 42,
    }


def test_materialization_preserves_context_and_original_ids_without_overwriting(tmp_path, cached_source):
    # 用缓存夹具准备数据，核对题目标识与上下文完整，并检查跨协议重新准备不覆盖旧文件。
    output = tmp_path / "prepared"
    ids_path = tmp_path / "submitted/ids.json"
    manifest = prepare_stratified_hotpotqa(output, ids_output=ids_path, **cached_source)
    assert verify_manifest(output) == manifest
    assert manifest["source"]["protocol_status"] == "provisional"
    assert manifest["source"]["test_count_resolution"] == "3_user_specified"
    assert manifest["source"]["sampling"]["test_count"] == 3
    assert manifest["source"]["instruction"]["sha256"] == file_sha256(cached_source["protocol_path"])
    submitted = json.loads(ids_path.read_text(encoding="utf-8"))
    for split in ("train", "val", "test"):
        examples = load_split(output, split, dataset="hotpotqa")
        assert submitted[f"{split}_ids"] == [row.id for row in examples]
        assert all("first paragraph" in row.context and "second paragraph" in row.context for row in examples)
        assert all("reference-only" not in row.context for row in examples)
    original = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in output.iterdir()}
    assert prepare_stratified_hotpotqa(output, ids_output=ids_path, **cached_source) == manifest
    assert original == {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in output.iterdir()}
    with pytest.raises(FileExistsError, match="different sampling protocol"):
        prepare_stratified_hotpotqa(output, ids_output=ids_path, **{**cached_source, "seed": 127})


@pytest.mark.parametrize("changed_contents", [False, True])
def test_cli_reuses_renamed_instruction_without_rewriting_frozen_files(
    tmp_path, cached_source, monkeypatch, changed_contents,
):
    # 模拟说明迁移或改写，检查允许的换名复用原件，内容变化按协议校验拒绝。
    from scripts import prepare_hotpotqa as cli

    output = tmp_path / "prepared"
    archive = tmp_path / "submitted/hotpotqa.json"
    ids_path = tmp_path / "submitted/ids.json"
    original_instruction = cached_source["protocol_path"]
    settings = {
        "raw_cache_dir": str(cached_source["cache_dir"]), "hotpotqa_source": "official-public",
        "hotpotqa_download_mode": "parquet", "hotpotqa_revision": cached_source["hf_revision"],
        "hotpotqa_raw_train": None, "hotpotqa_raw_val": None, "hotpotqa_raw_test": None,
        "train_count": 6, "val_count": 3, "test_count": 3, "seed": cached_source["seed"],
        "hotpotqa_train_per_level": 2, "hotpotqa_val_per_level": 1, "hotpotqa_test_count": 3,
        "hotpotqa_protocol_file": str(original_instruction), "hotpotqa_ids_output": str(ids_path),
    }
    config = {"preparation": settings, "data": {"split_dir": str(output), "manifest": str(archive)}}
    monkeypatch.setattr(cli, "load_config", lambda *args, **kwargs: config)
    monkeypatch.setattr("sys.argv", ["prepare_hotpotqa.py", "--stratified"])
    cli.main()
    frozen = {
        path: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in [*output.iterdir(), archive, ids_path]
    }
    recorded_instruction = json.loads(archive.read_text(encoding="utf-8"))["source"]["instruction"]
    renamed = original_instruction.with_name("hotpot_split.md")
    original_instruction.rename(renamed)
    settings["hotpotqa_protocol_file"] = str(renamed)
    if changed_contents:
        renamed.write_bytes(renamed.read_bytes() + b"\nChanged sampling counts")
        with pytest.raises(FileExistsError, match="different sampling protocol"):
            cli.main()
    else:
        cli.main()
        existing = json.loads(archive.read_text(encoding="utf-8"))
        assert existing["source"]["instruction"] == recorded_instruction
    assert all((path.read_bytes(), path.stat().st_mtime_ns) == snapshot for path, snapshot in frozen.items())


def test_corrupted_raw_cache_is_rejected_before_any_prepared_output(tmp_path, cached_source):
    # 篡改临时缓存分片，断言无法通过收据核验且不会生成准备结果。
    source = next(cached_source["cache_dir"].rglob("train-*.parquet"))
    source.write_bytes(source.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="receipt"):
        prepare_stratified_hotpotqa(tmp_path / "prepared", **cached_source)
    assert not (tmp_path / "prepared").exists()


def test_missing_official_shard_is_not_silently_sampled(tmp_path, cached_source):
    # 从缓存缺少一个官方分片，断言流程报告来源不完整。
    source = next(cached_source["cache_dir"].rglob("train-*.parquet"))
    source.rename(source.with_name("train-00000-of-00002.parquet"))
    with pytest.raises(FileNotFoundError, match="shard set is incomplete"):
        prepare_stratified_hotpotqa(tmp_path / "prepared", **cached_source)


@pytest.mark.parametrize("test_count", [200, 1000])
def test_cli_uses_provisional_preset_and_archives_exact_manifest_bytes(tmp_path, monkeypatch, test_count):
    # 模拟分层命令的配置和准备调用，核对预设、测试规模与发布清单字节。
    from scripts import prepare_hotpotqa as cli

    output = tmp_path / "prepared"
    archive = tmp_path / "submitted/hotpotqa.json"
    settings = {
        "raw_cache_dir": str(tmp_path / "raw"), "hotpotqa_source": "official-public",
        "hotpotqa_download_mode": "parquet", "hotpotqa_revision": "a" * 40,
        "hotpotqa_raw_train": None, "hotpotqa_raw_val": None, "hotpotqa_raw_test": None,
        "train_count": 100, "val_count": 30, "test_count": 50, "seed": 42,
        "hotpotqa_train_per_level": 100, "hotpotqa_val_per_level": 50, "hotpotqa_test_count": test_count,
        "hotpotqa_protocol_file": str(tmp_path / "professor.md"),
        "hotpotqa_ids_output": str(tmp_path / "submitted/ids.json"),
    }
    manifest = {"source": {"protocol_status": "provisional"}, "splits": {
        split: {"count": count} for split, count in (("train", 300), ("val", 150), ("test", test_count))
    }}
    encoded = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")

    def load(path, presets):
        # 接收命令查询的配置路径和预设，记录所用预设并返回模拟配置。
        assert presets == ["course", "hotpotqa.provisional"]
        return {"preparation": settings, "data": {"split_dir": str(output), "manifest": str(archive)}}

    def prepare(path, **options):
        # 接收目标路径和采样选项，记录参数并返回供命令打印的模拟清单。
        assert path == output
        assert options["seed"] == 42
        assert options["train_per_level"] == 100 and options["val_per_level"] == 50
        assert options["test_count"] == test_count
        output.mkdir()
        (output / "split_manifest.json").write_bytes(encoded)
        return manifest

    monkeypatch.setattr(cli, "load_config", load)
    monkeypatch.setattr(cli, "prepare_stratified_hotpotqa", prepare)
    monkeypatch.setattr("sys.argv", ["prepare_hotpotqa.py", "--stratified"])
    cli.main()
    assert archive.read_bytes() == encoded


@pytest.mark.parametrize("bad_options", [["--overwrite"], ["--train", "100"], ["--source", "course"]])
def test_stratified_cli_rejects_incompatible_legacy_modes(monkeypatch, bad_options):
    # 传入不兼容的历史模式选项，断言分层命令在取数前报告参数冲突。
    from scripts import prepare_hotpotqa as cli

    config = {
        "data": {"split_dir": "unused"},
        "preparation": {
            "raw_cache_dir": "unused", "hotpotqa_source": "official-public",
            "hotpotqa_download_mode": "parquet", "hotpotqa_revision": "a" * 40,
            "hotpotqa_raw_train": None, "hotpotqa_raw_val": None, "hotpotqa_raw_test": None,
            "train_count": 100, "val_count": 30, "test_count": 50, "seed": 42,
        },
    }
    monkeypatch.setattr(cli, "load_config", lambda *args, **kwargs: config)
    monkeypatch.setattr("sys.argv", ["prepare_hotpotqa.py", "--stratified", *bad_options])
    with pytest.raises(SystemExit) as failure:
        cli.main()
    assert failure.value.code == 2


def test_rebuild_with_archived_ids_validates_before_publish(tmp_path, cached_source):
    # 准备一个有旧题目档案的目标，检查不符的重建结果不会被发布为冻结数据。
    original = tmp_path / "original"
    ids = tmp_path / "ids.json"
    manifest = prepare_stratified_hotpotqa(original, ids_output=ids, **cached_source)
    reference = original / "split_manifest.json"
    reference.write_bytes(reference.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    saved = reference.read_bytes(), ids.read_bytes()
    rebuilt = tmp_path / "rebuilt"
    actual = prepare_stratified_hotpotqa(rebuilt, ids_output=ids, reference=reference, **cached_source)
    assert actual == manifest
    assert verify_manifest(rebuilt) == manifest
    assert (rebuilt / "split_manifest.json").read_bytes() == reference.read_bytes()
    assert (reference.read_bytes(), ids.read_bytes()) == saved

    invalid = tmp_path / "wrong-reference.json"
    manifest["splits"]["val"]["sha256"] = "0" * 64
    invalid.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest differs"):
        prepare_stratified_hotpotqa(tmp_path / "new", ids_output=ids, reference=invalid, **cached_source)
    assert not (tmp_path / "new").exists()
    assert (reference.read_bytes(), ids.read_bytes()) == saved


def test_only_released_v2_accepts_the_exact_instruction_revision(tmp_path):
    # 比较两份发布说明与未登记内容，断言仅锁定 v2 分区可接受说明修订。
    from repro.config import PROJECT_ROOT
    from repro.datasets.protocol import V2_REFERENCE, instruction_versions

    historical = json.loads(V2_REFERENCE.read_bytes())["source"]["instruction"]
    current_path = PROJECT_ROOT / "hotpot_split.md"
    archived = PROJECT_ROOT / "docs/hotpot-split-v2-original.md"
    assert instruction_versions(archived, V2_REFERENCE)[0] == historical
    sampling, active = instruction_versions(current_path, V2_REFERENCE)
    assert sampling == historical
    assert active == {"path": current_path.name, "sha256": file_sha256(current_path)}
    other = tmp_path / "unreleased.md"
    other.write_bytes(current_path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="both released versions"):
        instruction_versions(other, V2_REFERENCE)
    different_ref = tmp_path / "other.json"
    different_ref.write_bytes(V2_REFERENCE.read_bytes() + b"\n")
    assert instruction_versions(current_path, different_ref) == (active, active)
