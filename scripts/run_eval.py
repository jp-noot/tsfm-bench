"""Evaluate a model on one or more tasks.

Example:
    python scripts/run_eval.py --model configs/models/seasonal_naive.yaml \
                               --task configs/tasks/example.yaml
"""

import argparse
from pathlib import Path

import yaml

from tsfm_bench.models import get_model
from tsfm_bench.runner import run_task
from tsfm_bench.tasks import Task

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, help="model configuration YAML")
parser.add_argument("--task", required=True, nargs="+", help="task YAML (one or more)")
parser.add_argument("--batch-size", type=int, default=32)
args = parser.parse_args()

with open(args.model) as f:
    cfg = yaml.safe_load(f)
model = get_model(cfg.pop("name"), **cfg)

for task_path in args.task:
    metrics = run_task(model, Task.from_yaml(task_path), root=ROOT, batch_size=args.batch_size)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()})
