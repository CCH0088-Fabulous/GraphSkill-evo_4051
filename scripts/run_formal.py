# 提供正式开发、分层 HotpotQA、冻结测试与续跑的命令行入口。不同分支的配置权限随实验阶段而定。
"""Dispatch member A's development comparisons or frozen held-out evaluation."""

import argparse
import json

from repro.experiments.formal import DATASETS, run_formal
from repro.experiments.heldout import resume_heldout, run_heldout
from repro.experiments.provisional import run_provisional


def main(argv: list[str] | None = None) -> int:
    # 接收可选参数列表，按实验阶段分派开发、测试或续跑，依据最终批次状态返回退出码。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--dataset", choices=DATASETS, help="Run course development for one dataset only")
    parser.add_argument(
        "--test-from-batch",
        help="Use a completed validation-only batch for one dataset, with seeds in order 0 42 127",
    )
    parser.add_argument(
        "--resume-heldout", metavar="BATCH",
        help="Continue an interrupted held-out batch directory; finished subruns are kept",
    )
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    parser.add_argument(
        "--provisional-hotpotqa", action="store_true",
        help="Use the provisional stratified 300/150/1000 HotpotQA protocol; never infer on test",
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, help="Distinct experiment seeds for the selected dataset/protocol",
    )
    args = parser.parse_args(argv)
    # 续跑和首次冻结测试各自从已登记的资料取设置，命令行覆盖仅用于允许配置的开发入口。
    if args.resume_heldout:
        if (
            args.test_from_batch or args.config or args.set
            or args.seeds is not None or args.provisional_hotpotqa or args.dataset
        ):
            parser.error("--resume-heldout uses the frozen batch plan; no other options are accepted")
        report = resume_heldout(args.resume_heldout)
        summary = json.loads((report / "summary.json").read_text(encoding="utf-8"))
        return 0 if summary["status"] == "completed" else 1
    if args.test_from_batch:
        if args.config or args.set or args.seeds is not None or args.provisional_hotpotqa or args.dataset:
            parser.error("--test-from-batch uses the frozen source plan; config/set/seeds are not accepted")
        report = run_heldout(args.test_from_batch)
        summary = json.loads((report / "summary.json").read_text(encoding="utf-8"))
        return 0 if summary["status"] == "completed" else 1
    if args.dataset and args.provisional_hotpotqa:
        parser.error("--dataset and --provisional-hotpotqa select different protocols; choose one")
    if args.seeds is not None and not (args.provisional_hotpotqa or args.dataset):
        parser.error("--seeds requires --dataset or --provisional-hotpotqa")
    if args.seeds is not None and any(item.split("=", 1)[0] == "experiment.seed" for item in args.set):
        parser.error("Specify experiment seeds with either --seeds or --set experiment.seed, not both")
    report = (
        run_provisional(args.config or "config.yaml", args.set, seeds=args.seeds)
        if args.provisional_hotpotqa else run_formal(
            args.config or "config.yaml", args.set,
            datasets=(args.dataset,) if args.dataset else DATASETS, seeds=args.seeds,
        )
    )
    summary = json.loads((report / "summary.json").read_text(encoding="utf-8"))
    return 0 if summary["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
