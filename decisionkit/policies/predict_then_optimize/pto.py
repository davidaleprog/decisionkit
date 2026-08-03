from abc import ABC, abstractmethod
from typing import Mapping

class PredictThenOptimizePolicy():
    """
    A policy that first predicts future states using a forecaster and then optimizes actions based on those predictions.
    """
    def __init__(self, problem: Problem, forecaster: Forecaster, optimizer: Optimizer):
        super().__init__(problem, forecaster)
        self.optimizer = optimizer

    def select_action(self, current_state: dict, current_context: dict = None) -> dict:
        # Predict future states using the forecaster
        predicted_states = self.forecaster.predict(current_state, current_context)
        
        # Optimize actions based on predicted states
        optimized_actions = self.optimizer.optimize(predicted_states)
        
        return optimized_actions