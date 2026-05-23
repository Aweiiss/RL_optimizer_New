from abc import ABC, abstractmethod


class SearchMethod(ABC):
    @abstractmethod
    def find_optimal_strategy(self):
        raise NotImplementedError
