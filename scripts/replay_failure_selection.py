# 提供开发反馈回放的命令行入口，帮助核对所选训练失败是否关联到实际变异。
"""Replay recorded development selectors and mutation feedback."""

import argparse
import json
from pathlib import Path

from repro.evaluation.development_replay import replay


def main() -> None:
    # 从命令行读取完成的开发运行目录，将回放和关联结果以 JSON 打印到终端。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(replay(parser.parse_args().run), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
