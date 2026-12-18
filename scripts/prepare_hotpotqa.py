# 提供 HotpotQA 数据准备入口，支持课程原件、公开历史切分和当前固定版本的分层切分。
"""Prepare course-provided files, or a disclosed custom official-public HotpotQA subset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from repro.config import load_config, resolve_path
from repro.datasets.hotpotqa import prepare_hotpotqa, prepare_public_hotpotqa
from repro.datasets.hotpotqa_sampling import prepare_stratified_hotpotqa


def main() -> None:
    # 解析数据源、分层参数和输出位置，根据选项选择对应准备函数，打印生成或验证后的分区清单。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml", help="Shared preparation settings")
    parser.add_argument("--source", choices=("official-public", "course"))
    parser.add_argument("--stratified", action="store_true", help="Prepare provisional professor protocol")
    parser.add_argument("--train-per-level", type=int)
    parser.add_argument("--val-per-level", type=int)
    parser.add_argument("--protocol-file", type=Path)
    parser.add_argument("--ids-output", type=Path)
    parser.add_argument("--raw-train", type=Path)
    parser.add_argument(
        "--raw-val", type=Path, help="Course validation file, or official dev file in public mode"
    )
    parser.add_argument("--raw-test", type=Path, help="Course-provided labeled test file")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--train", type=int)
    parser.add_argument("--val", type=int)
    parser.add_argument("--test", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--download-mode", choices=("parquet", "viewer"))
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--revision", help="Fixed official dataset revision in parquet mode")
    parser.add_argument("--no-course-limits", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config = load_config(
        args.config, presets=["course", "hotpotqa.provisional" if args.stratified else "hotpotqa.course"]
    )
    settings = config["preparation"]
    output = args.output if args.output is not None else resolve_path(config["data"]["split_dir"])
    cache_dir = args.cache_dir or resolve_path(settings["raw_cache_dir"])
    source = args.source or settings["hotpotqa_source"]
    download_mode = args.download_mode or settings["hotpotqa_download_mode"]
    raw_paths = {
        split: getattr(args, f"raw_{split}")
        or (resolve_path(settings[f"hotpotqa_raw_{split}"]) if settings[f"hotpotqa_raw_{split}"] else None)
        for split in ("train", "val", "test")
    }
    revision = args.revision
    if revision is None and download_mode != "viewer":
        revision = settings["hotpotqa_revision"]
    sizes = {
        split: getattr(args, split) if getattr(args, split) is not None else settings[f"{split}_count"]
        for split in ("train", "val", "test")
    }
    options = {
        "seed": args.seed if args.seed is not None else settings["seed"],
        "course_limits": not args.no_course_limits,
        "overwrite": args.overwrite,
    }
    # 正式分层模式单独核对原始缓存、难度、说明和 ID 清单，与历史准备流程分开。
    if args.stratified:
        if (
            args.overwrite or any(raw_paths.values())
            or args.source == "course" or args.download_mode == "viewer"
        ):
            parser.error("Stratified mode uses pinned local Parquet and never overwrites frozen data")
        if args.train is not None or args.val is not None:
            parser.error("Stratified mode uses --train-per-level and --val-per-level")
        archive = resolve_path(config["data"]["manifest"])
        manifest = prepare_stratified_hotpotqa(
            output,
            cache_dir=cache_dir,
            reference=archive,
            hf_revision=revision,
            protocol_path=args.protocol_file or resolve_path(settings["hotpotqa_protocol_file"]),
            train_per_level=(
                args.train_per_level
                if args.train_per_level is not None else settings["hotpotqa_train_per_level"]
            ),
            val_per_level=(
                args.val_per_level if args.val_per_level is not None else settings["hotpotqa_val_per_level"]
            ),
            test_count=args.test if args.test is not None else settings["hotpotqa_test_count"],
            seed=options["seed"],
            ids_output=args.ids_output or resolve_path(settings["hotpotqa_ids_output"]),
        )
        content = (output / "split_manifest.json").read_bytes()
        if archive.exists():
            if archive.read_bytes() != content:
                raise FileExistsError(f"Archived data manifest differs: {archive}")
        else:
            archive.parent.mkdir(parents=True, exist_ok=True)
            with archive.open("xb") as stream:
                stream.write(content)
    elif source == "course":
        paths = {split: path for split, path in raw_paths.items() if path is not None}
        manifest = prepare_hotpotqa(paths, output, sizes, **options)
    else:
        if raw_paths["test"] is not None:
            parser.error("Public mode uses labeled official dev as local test; --raw-test is for course mode")
        manifest = prepare_public_hotpotqa(
            output,
            sizes,
            raw_train_path=raw_paths["train"],
            raw_dev_path=raw_paths["val"],
            download_mode=download_mode,
            cache_dir=cache_dir,
            hf_revision=revision,
            **options,
        )
    print(
        json.dumps(
            {
                "output": str(output),
                "counts": {split: info["count"] for split, info in manifest["splits"].items()},
                "source": manifest["source"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
