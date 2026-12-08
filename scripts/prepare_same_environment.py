"""Freeze existing original/combined objects for the authorized same-environment review."""

import argparse
import json

from repro.experiments.same_environment_plan import prepare_same_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--accept-missing-historical-gpu", action="store_true")
    args = parser.parse_args()
    batch = prepare_same_environment(
        args.config, accept_missing_historical_gpu=args.accept_missing_historical_gpu
    )
    print(json.dumps({"batch": str(batch), "base_qa_calls": 100, "model_requests": 0}))


if __name__ == "__main__":
    main()
