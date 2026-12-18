# 提供 A30 固定计划的预检或执行入口，生成用于 C 逐题复核的测试结果。
"""Execute or preflight a frozen fixed-50 same-environment review."""

import argparse
import json
from pathlib import Path

from repro.experiments.same_environment import execute_plan, validate_plan


def main() -> int:
    # 读取计划路径和是否仅预检的标志，打印任务数量或执行状态，并返回对应的退出码。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        plan = validate_plan(args.plan)
        print(json.dumps({"plan": str(args.plan), "new_jobs": len(plan["jobs"]),
                          "new_base_qa_calls": 50 * len(plan["jobs"]), "model_requests": 0}))
        return 0
    batch = execute_plan(args.plan)
    summary = json.loads((batch / "summary.json").read_text(encoding="utf-8"))
    print(json.dumps({"batch": str(batch), "status": summary["status"], "error": summary["error"]}))
    return 0 if summary["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
