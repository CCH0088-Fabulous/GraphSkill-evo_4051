"""Audit eight preserved SearchQA development groups without model requests."""

import argparse
import json
from pathlib import Path

from repro.config import load_config, resolve_path
from repro.evaluation.development_audit import audit_development


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--exploration-root", type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, action="append", default=[])
    parser.add_argument("--report-root", type=Path)
    args = parser.parse_args()
    if args.exploration_root is None:
        config = load_config(args.config, presets=["exploration"])
        exploration_root = resolve_path(config["experiment"]["output_root"])
    else:
        exploration_root = resolve_path(args.exploration_root)
    report_root = (
        resolve_path(args.report_root)
        if args.report_root is not None
        else exploration_root / "reports/development-audit"
    )
    report = audit_development(exploration_root, args.data_root, args.source_root, report_root)
    status = json.loads((report / "audit-results.json").read_text(encoding="utf-8"))["status"]
    print(json.dumps({"report": str(report), "status": status}, ensure_ascii=False))
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
