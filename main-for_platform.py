import argparse
import json
from pathlib import Path

import csv
import yaml

from rl_optimizer.util.task_graph import TaskGraph
from rl_optimizer.search.search_method.exhaustive_search import ExhaustiveSearch


def parse_optimizer_configs(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    algorithm_name = cfg["strategy"]["algorithm"]
    algo_file = Path("rl_config/algorithm") / f"{algorithm_name}.yaml"
    with open(algo_file, "r", encoding="utf-8") as f:
        algo_cfg = yaml.safe_load(f)

    cfg["algorithm_config"] = algo_cfg

    for task in algo_cfg["tasks"]:
        model_name = cfg[task]["model"]
        task_type = cfg[task].get("task_type", "train")
        model_path = Path("rl_config/model") / task_type / f"{model_name}.json"
        with open(model_path, "r", encoding="utf-8") as mf:
            cfg[task]["model_config"] = json.load(mf)

    return cfg


def persist_result_to_csv(result: dict, output_path: str) -> None:
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=result.keys())
        writer.writeheader()
        writer.writerow(result)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="result.csv")
    args = parser.parse_args()

    config = parse_optimizer_configs(args.config)
    graph = TaskGraph(config)
    searcher = ExhaustiveSearch(task_graph=graph, config=config)
    result = searcher.find_optimal_strategy()
    persist_result_to_csv(result, args.output)
    print(f"saved to {args.output}: {result}")


if __name__ == "__main__":
    main()
