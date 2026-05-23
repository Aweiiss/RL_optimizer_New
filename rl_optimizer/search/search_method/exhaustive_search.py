from rl_optimizer.evaluation.fast.infer import FastInferCostModel
from rl_optimizer.evaluation.fast.train import FastTrainCostModel
from rl_optimizer.evaluation.multi_task.multi_task_cost import MultiTaskCostModel
from rl_optimizer.search.search_method.base import SearchMethod
from rl_optimizer.search.search_space import build_parallel_space


class ExhaustiveSearch(SearchMethod):
    def __init__(self, task_graph, config):
        self.task_graph = task_graph
        self.config = config
        self.infer_model = FastInferCostModel()
        self.train_model = FastTrainCostModel()

    def find_optimal_strategy(self):
        best = {"latency": float("inf"), "strategy": {}}
        algo_cfg = self.config["algorithm_config"]

        per_task_spaces = {t: build_parallel_space(self.config[t]) for t in algo_cfg["tasks"]}
        for task in algo_cfg["tasks"]:
            # 简化：每个任务仅取搜索空间中的首个策略，可扩展为全组合遍历
            parallel = per_task_spaces[task][0]
            if "train" in task:
                cost = self.train_model.get_cost(parallel_config=parallel)
            else:
                cost = self.infer_model.get_cost(parallel_config=parallel)
            self.task_graph.set_task_cost(task, cost)

        latency = MultiTaskCostModel.get_latency(
            task_graph=self.task_graph,
            algorithm=self.config["strategy"]["algorithm"],
            pipeline_mode=self.config["strategy"]["pipeline_mode"],
            total_batch_size=self.config["total_batch_size"],
            global_batch_size=self.config["global_batch_size"],
        )
        if latency < best["latency"]:
            best = {"latency": latency, "strategy": {t: per_task_spaces[t][0] for t in algo_cfg["tasks"]}}
        return best
