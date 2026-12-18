# 从固定版本的本地 HotpotQA 分片构造当前分层数据。训练与验证按难度从官方训练池互斥抽取，项目测试用官方开发池。
"""Build disjoint, difficulty-stratified HotpotQA splits from a pinned local cache."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from repro.contracts import QAExample
from repro.datasets.hotpotqa import hotpotqa_example
from repro.datasets.io import SPLITS, iter_records
from repro.datasets.manifests import file_sha256, freeze_splits, verify_manifest, verify_manifest_reference
from repro.datasets.protocol import instruction_versions, same_source_after_instruction_rename

LEVELS = ("easy", "medium", "hard")
SAMPLER = "sha256_seeded_id_rank_v1"


def select_stratified_ids(
    training: Mapping[str, str],
    development: Sequence[str],
    *,
    train_per_level: int,
    val_per_level: int,
    test_count: int,
    seed: int,
) -> dict[str, list[str]]:
    # 接收训练题的难度索引、开发题标识、每层规模和种子，返回互斥的训练、验证、测试标识列表。
    """Select from IDs and difficulty alone, independently of input order or answers."""
    for value in (train_per_level, val_per_level, test_count, seed):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("Sampling sizes and seed must be non-negative integers")
    if len(set(development)) != len(development) or set(training).intersection(development):
        raise ValueError("Official source IDs must be unique and train/dev disjoint")
    if set(training.values()).difference(LEVELS):
        raise ValueError("Training records must use original easy, medium, or hard difficulty labels")

    def ranked(ids: Sequence[str], role: str, level: str = "") -> list[str]:
        # 接收标识列表、抽样用途和难度层，返回由种子与内容决定的确定性排序。
        def rank(identity: str) -> tuple[bytes, str]:
            # 接收一个原始标识，结合种子、用途和难度生成摘要，再用该标识作并列时的排序键。
            key = json.dumps([SAMPLER, seed, role, level, identity], separators=(",", ":"))
            return hashlib.sha256(key.encode("utf-8")).digest(), identity

        return sorted(ids, key=rank)

    selected = {split: [] for split in SPLITS}
    for level in LEVELS:
        pool = ranked(
            [identity for identity, label in training.items() if label == level], "train-val", level
        )
        if len(pool) < train_per_level + val_per_level:
            raise ValueError(f"Insufficient {level} questions for disjoint train and validation sampling")
        selected["train"].extend(pool[:train_per_level])
        selected["val"].extend(pool[train_per_level : train_per_level + val_per_level])
    if len(development) < test_count:
        raise ValueError("Insufficient official development questions for the project test split")
    selected["test"] = ranked(development, "test")[:test_count]
    return selected


def _cached_sources(cache_dir: Path, revision: str) -> tuple[dict[str, list[Path]], dict[str, Any]]:
    # 接收缓存根目录和固定版本，检查分片编号与下载收据，返回分区路径及对应收据。
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("A full pinned Hugging Face dataset revision is required")
    root = cache_dir / "hotpotqa--hotpot_qa" / revision
    paths = {
        "train": sorted((root / "distractor").glob("train-*.parquet")),
        "test": sorted((root / "distractor").glob("validation-*.parquet")),
    }
    if not all(paths.values()):
        raise FileNotFoundError("Pinned train/dev Parquet cache is incomplete; no download attempted")
    for split, files in paths.items():
        prefix = "train" if split == "train" else "validation"
        matches = [re.fullmatch(rf"{prefix}-(\d+)-of-(\d+)\.parquet", path.name) for path in files]
        if not all(matches):
            raise ValueError("Unexpected HotpotQA Parquet shard filename")
        parts = [(int(match[1]), int(match[2])) for match in matches if match is not None]
        totals = {total for _, total in parts}
        if len(totals) != 1 or {index for index, _ in parts} != set(range(parts[0][1])):
            raise FileNotFoundError("Pinned HotpotQA Parquet shard set is incomplete")
    receipts = {}
    for files in paths.values():
        for path in files:
            relative = path.relative_to(root).as_posix()
            receipt = json.loads(path.with_suffix(path.suffix + ".download.json").read_text(encoding="utf-8"))
            url = f"https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/{revision}/{relative}?download=true"
            if (
                receipt.get("url") != url
                or receipt.get("bytes") != path.stat().st_size
                or receipt.get("sha256") != file_sha256(path)
            ):
                raise ValueError(f"Pinned raw dataset receipt does not match {path}")
            receipts[relative] = receipt
    return paths, receipts


def _index(paths: list[Path], *, difficulty: bool) -> dict[str, str]:
    # 接收原始 Parquet 分片与是否需要难度的标志，只读所需列，返回原始题目标识与难度索引。
    import pyarrow.parquet as parquet

    result = {}
    for path in paths:
        source = parquet.ParquetFile(path)
        identity_field = "_id" if "_id" in source.schema_arrow.names else "id"
        columns = [identity_field, "level"] if difficulty else [identity_field]
        for batch in source.iter_batches(batch_size=4096, columns=columns):
            for record in batch.to_pylist():
                identity = record[identity_field]
                if not isinstance(identity, str) or not identity or identity in result:
                    raise ValueError("Source contains a missing or duplicate original question ID")
                result[identity] = record["level"] if difficulty else ""
    return result


def _materialize(paths: list[Path], ids: dict[str, list[str]]) -> dict[str, list[QAExample]]:
    # 接收原始分片和按分区列出的入选标识，找齐对应题目并按指定顺序返回标准样本。
    wanted = {identity: split for split, identities in ids.items() for identity in identities}
    examples: dict[str, QAExample] = {}
    for path in paths:
        for record in iter_records(path):
            identity = record.get("_id", record.get("id"))
            if identity in wanted:
                examples[identity] = hotpotqa_example(record, wanted[identity])
    if set(examples) != set(wanted):
        raise ValueError("Selected original IDs could not all be materialized")
    return {split: [examples[identity] for identity in identities] for split, identities in ids.items()}


def _export_ids(manifest: dict[str, Any], target: Path | None) -> None:
    # 接收冻结清单和可选输出路径，导出各分区的原始题目标识，已有目标时验证内容一致。
    if target is None:
        return
    data = {f"{split}_ids": manifest["splits"][split]["ids"] for split in SPLITS}
    encoded = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if target.exists():
        if target.read_bytes() != encoded:
            raise FileExistsError(f"Original ID archive differs: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(encoded)


def prepare_stratified_hotpotqa(
    output_dir: str | Path,
    *,
    cache_dir: str | Path,
    hf_revision: str,
    protocol_path: str | Path,
    train_per_level: int = 100,
    val_per_level: int = 50,
    test_count: int = 1000,
    seed: int = 42,
    ids_output: str | Path | None = None,
    reference: Path | None = None,
) -> dict[str, Any]:
    # 接收输出位置、原始数据缓存、版本、说明和抽样参数，复用或构造经校验的固定分区。
    # 返回冻结数据清单，并在指定时导出题目标识原件。
    """Prepare the provisional professor protocol without replacing prior splits or downloading."""
    output = Path(output_dir)
    ids_target = Path(ids_output) if ids_output is not None else None
    recorded_instruction, _ = instruction_versions(Path(protocol_path), reference)
    paths, receipts = _cached_sources(Path(cache_dir), hf_revision)
    source = {
        "kind": "official_public_stratified",
        "dataset": "hotpotqa/hotpot_qa",
        "config": "distractor",
        "revision": hf_revision,
        "retrieval_backend": "revision_pinned_local_parquet",
        "raw_files": receipts,
        "official_repository": "https://github.com/hotpotqa/hotpot",
        "partition_policy": "official_train -> disjoint stratified train+val; official_validation -> test",
        "course_split_verified": False,
        "protocol_status": "provisional",
        "test_count_resolution": f"{test_count}_user_specified",
        "instruction": recorded_instruction,
        "sampling": {
            "method": SAMPLER,
            "seed": seed,
            "difficulty_counts": {
                "train": dict.fromkeys(LEVELS, train_per_level),
                "val": dict.fromkeys(LEVELS, val_per_level),
            },
            "test_count": test_count,
            "procedure": (
                "Seeded SHA-256 rank within each original difficulty; train first, val next; dev separately"
            ),
        },
    }
    sizes = {"train": 3 * train_per_level, "val": 3 * val_per_level, "test": test_count}
    manifest_path = output / "split_manifest.json"
    # 已有准备结果先核对版本、抽样协议和规模，再决定能否原样复用。
    if manifest_path.exists():
        manifest = verify_manifest(output)
        if (
            manifest["dataset"] != "hotpotqa"
            or manifest["seed"] != seed
            or not same_source_after_instruction_rename(manifest["source"], source)
            or {split: info["count"] for split, info in manifest["splits"].items()} != sizes
        ):
            raise FileExistsError("Existing data use a different sampling protocol; choose a new directory")
        if reference is not None and reference.exists():
            verify_manifest_reference(manifest, reference)
        _export_ids(manifest, ids_target)
        return manifest
    if ids_target is not None and ids_target.exists() and not (reference and reference.is_file()):
        raise FileExistsError(f"ID archive exists without its prepared split manifest: {ids_target}")
    # 先在只含标识和难度的索引上抽样，再读取入选题目的完整上下文与参考答案。
    training = _index(paths["train"], difficulty=True)
    development = _index(paths["test"], difficulty=False)
    ids = select_stratified_ids(
        training, list(development), train_per_level=train_per_level,
        val_per_level=val_per_level, test_count=test_count, seed=seed,
    )
    by_split = _materialize(paths["train"], {split: ids[split] for split in ("train", "val")})
    by_split.update(_materialize(paths["test"], {"test": ids["test"]}))
    # Verify generated data against released IDs and checksums before publishing it.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        prepared = Path(staging) / "prepared"
        manifest = freeze_splits(
            "hotpotqa", by_split, prepared, sizes, seed=seed, course_limits=False, source=source
        )
        if reference is not None and reference.exists():
            archived = reference.read_bytes()
            if manifest != json.loads(archived):
                raise ValueError("Rebuilt HotpotQA manifest differs from the frozen reference")
            # Preserve the original serialization as well as its provenance and split hashes.
            (prepared / "split_manifest.json").write_bytes(archived)
        if ids_target is not None and ids_target.exists():
            _export_ids(manifest, ids_target)
        if output.exists():
            if any(output.iterdir()):
                raise FileExistsError(f"Prepared data directory is not empty: {output}")
            output.rmdir()  # Windows cannot atomically replace an existing directory.
        prepared.replace(output)
    _export_ids(manifest, ids_target)
    return manifest
