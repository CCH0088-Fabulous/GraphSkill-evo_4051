# 提供两套真实数据试跑的命令行入口。C 可用它执行独立验收并找到批次证据目录。
"""Run both local real-data pilots and print their batch report directory."""

import argparse
import json

from repro.experiments.pilot import run_pilots


def main(argv: list[str] | None = None) -> int:
    # 接收可选命令行参数，应用试跑覆盖设置并打印批次路径，按完成状态返回退出码。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    args = parser.parse_args(argv)
    path = run_pilots(args.set)
    print(path, flush=True)
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    return 0 if summary["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
