from itertools import product


def build_parallel_space(task_cfg: dict):
    keys = task_cfg.get("parallel_strategy", ["tp", "dp", "pp", "cp"])
    candidates = task_cfg.get("parallel_candidates", {k: [1, 2, 4] for k in keys})
    combos = product(*[candidates[k] for k in keys])
    return [dict(zip(keys, c)) for c in combos]
