"""Replay recorded development selectors and mutation feedback."""

import argparse
import json
from pathlib import Path

from repro.evaluation.development_replay import replay


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(replay(parser.parse_args().run), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
