from abc import ABC, abstractmethod
from dataclasses import dataclass

@dataclass
class Decision:
    action: dict
    object_value: float
    metadata: dict



class policy(ABC):
    def __init__(self, problem:Problem):
        ...

    def train(self, train_data, **kwargs):
        return self

    @abstractmethod
    def decide(self, context: dict, state:dict, **kwargs)-> Decision:
        """Given a state, return an action."""
        pass

    @abstractmethod
    def should_retrain(self, iteration:int)-> bool:
        """Determine if the policy should be retrained."""
        return False # Default

    def retrain(self, context: dict, state:dict, **kwargs):
        """Retrain the policy based on the current context and state."""
        return self

