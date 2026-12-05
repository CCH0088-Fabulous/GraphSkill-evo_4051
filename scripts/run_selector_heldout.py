"""Run the four frozen SearchQA selector tests or their request-free preflight."""

import argparse
import json
from pathlib import Path

from repro.experiments.selector_heldout import load_selector_heldout_plan, run_selector_heldout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--source-batch", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        plan = load_selector_heldout_plan(args.config, args.source_batch)
        print(
            json.dumps(
                {
                    "source_batch": str(plan["source_batch"]),
                    "model_fingerprint_sha256": plan["model_identity"]["fingerprint_sha256"],
                    "test_ids": plan["manifest"]["splits"]["test"]["ids"],
                    "jobs": [
                        {
                            "name": job["name"],
                            "skill_sha256": job["skill_sha256"],
                            "decoder": job["config"]["model"],
                            "budget": job["config"]["budget"],
                        }
                        for job in plan["jobs"]
                    ],
                    "model_requests": 0,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    report = run_selector_heldout(args.config, args.source_batch)
    status = json.loads((report / "summary.json").read_text(encoding="utf-8"))["status"]
    print(json.dumps({"report": str(report), "status": status}, ensure_ascii=False))
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
