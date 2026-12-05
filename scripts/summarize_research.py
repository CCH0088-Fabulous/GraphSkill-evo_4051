"""Create metadata-checked historical and frozen-selector research tables."""

import argparse
import json
from pathlib import Path

from repro.evaluation.research_summary import summarize_research


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--selector-batch", type=Path, required=True)
    args = parser.parse_args()
    path = summarize_research(args.selector_batch, args.config)
    print(json.dumps({"report": str(path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
