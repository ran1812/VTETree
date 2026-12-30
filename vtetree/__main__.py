"""Command-line interface for VTETree."""

import argparse
import os
from pathlib import Path

from .data import load_examples


def main():
    parser = argparse.ArgumentParser(
        description="Run VTETree on processed VStar examples."
    )
    parser.add_argument(
        "--data", default="demo/examples", help="Directory of sample folders"
    )
    parser.add_argument("--output", type=Path, default=Path("runs/demo"))
    parser.add_argument("--model", default="gpt-4.1-2025-04-14")
    parser.add_argument(
        "--index", type=int, action="append", help="Zero-based index, repeatable"
    )
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument(
        "--check", action="store_true", help="Validate inputs locally and exit"
    )
    parser.add_argument(
        "--allow-code-execution",
        action="store_true",
        help="Allow model-generated Python to run with this process's permissions",
    )
    parser.add_argument(
        "--vstar",
        action="store_true",
        help="Select the 115 attribute and 76 spatial VStar samples",
    )
    args = parser.parse_args()
    rows = load_examples(args.data)
    indices = args.index if args.index is not None else range(len(rows))
    if args.vstar:
        groups = [
            [i for i, row in enumerate(rows) if row["sample_id"].startswith(prefix)]
            for prefix in ("direct_attributes@", "relative_position@")
        ]
        if [len(group) for group in groups] != [115, 76]:
            parser.error("VStar requires 115 attribute and 76 spatial samples")
        official = groups[0] + groups[1]
        if args.index is None:
            indices = official
        elif not set(indices).issubset(official):
            parser.error("Index outside the two VStar categories")
    if any(i < 0 or i >= len(rows) for i in indices) or args.max_steps < 1:
        parser.error("Check the sample indices and step limit")
    if args.check:
        for i in indices:
            print(i, rows[i]["sample_id"])
        return
    if not args.allow_code_execution:
        parser.error(
            "Use an isolated environment and explicitly pass --allow-code-execution"
        )
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory for each run")
    from dotenv import load_dotenv

    load_dotenv(Path(".env"))
    if not os.getenv("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY in the environment or .env")
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    from .models.initializer import TOOLS

    solver = build_solver(args.data, args.output, args.model, TOOLS, args.max_steps)
    solver.solve(indices)


def build_solver(data, output, model, tools, max_steps=5):
    from .models.executor import Executor
    from .models.initializer import metadata
    from .models.memory import MemoryTree
    from .models.planner import Planner
    from .solver import Solver

    cache = str(output / "cache")
    executor = Executor(model, cache, tools)
    planner = Planner(model, metadata(executor.tools), tools)
    return Solver(
        planner,
        MemoryTree(),
        executor,
        str(data),
        output_types="direct",
        max_steps=max_steps,
        root_cache_dir=cache,
        output_json_dir=str(output / "results"),
    )


if __name__ == "__main__":
    main()
