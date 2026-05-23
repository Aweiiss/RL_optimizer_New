from __future__ import annotations

import networkx as nx


class TaskGraph:
    def __init__(self, config_dict: dict):
        self.config_dict = config_dict
        self.graph = nx.MultiDiGraph()
        self._build_graph(config_dict)

    def _build_graph(self, config_dict: dict) -> None:
        algo_cfg = config_dict["algorithm_config"]
        for task in algo_cfg["tasks"]:
            self.graph.add_node(task, cost=None)

        for dep in algo_cfg.get("dependencies", []):
            self.graph.add_edge(dep["src"], dep["dst"], type=dep.get("type", "data"), cost=0.0)

    def set_task_cost(self, task_key: str, cost: float) -> None:
        self.graph.nodes[task_key]["cost"] = cost

    def get_task_cost(self, task_key: str) -> float:
        return self.graph.nodes[task_key].get("cost", 0.0)

    def set_dependency_cost(self, src: str, dst: str, cost: float) -> None:
        for _, _, key in self.graph.edges(src, dst, keys=True):
            self.graph[src][dst][key]["cost"] = cost

