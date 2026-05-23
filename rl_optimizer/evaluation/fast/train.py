from rl_optimizer.evaluation.base import TaskCostModel


class FastTrainCostModel(TaskCostModel):
    def get_cost(self, model_config_path=None, parallel_config=None, hardware=None, debug=False):
        scale = (parallel_config.get("tp", 1) * parallel_config.get("dp", 1)) if parallel_config else 1
        base = 180.0
        return base / max(scale, 1)
