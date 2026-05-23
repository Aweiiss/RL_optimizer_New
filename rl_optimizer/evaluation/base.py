from abc import ABC, abstractmethod


class TaskCostModel(ABC):
    @abstractmethod
    def get_cost(self, *args, **kwargs):
        raise NotImplementedError
