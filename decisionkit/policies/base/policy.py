from abc import ABC, abstractmethod
from dataclasses import dataclass
from decisionkit.problem import Problem
from decisionkit.utils import States, Decisions, Reward


@dataclass
class Decision:
    action: dict
    object_value: float
    metadata: dict



class BasePolicy(ABC):
    def __init__(self, Problem: Problem):
        self.objective = Problem.objective
        self.constraints = Problem.constraints
        self.uncertainty = Problem.uncertainty
        self.variables = Problem.variables
        

    @abstractmethod
    def decide(self, context: dict, state:dict, **kwargs)-> Decisions:
        """Given a state, return an action."""
        pass

    def train(self, train_data, **kwargs):
        return self


    @abstractmethod
    def should_retrain(self, iteration:int)-> bool:
        """Determine if the policy should be retrained."""
        return False # Default

    def retrain(self, context: dict, state:dict, **kwargs):
        """Retrain the policy based on the current context and state."""
        return self
