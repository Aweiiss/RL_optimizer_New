class MultiTaskCostModel:
    @staticmethod
    def get_latency(task_graph, algorithm, pipeline_mode, total_batch_size, global_batch_size):
        k = max(total_batch_size // global_batch_size, 1)
        costs = [task_graph.get_task_cost(t) for t in task_graph.graph.nodes]
        if not costs:
            return 0.0
        if pipeline_mode == "mini_batch_sync":
            return sum(costs) * k
        if pipeline_mode == "one_step_async":
            return (costs[0] + max(costs[0], sum(costs[1:]))) * max(k - 1, 1)
        return costs[0] + sum(costs[1:]) * max(k - 1, 1)

    @staticmethod
    def get_memory(task_graph, resource_group_config):
        return sum(resource_group_config.values()) if resource_group_config else 0
