from decisionkit.policies.predict_then_optimize.pto import PredictThenOptimizePolicy
class DFF(PredictThenOptimizePolicy):
    """
    A policy that first predicts future states using a forecaster and then optimizes actions based on those predictions.
    """
    def __init__(self, problem: Problem, forecaster: Forecaster, optimizer: Optimizer):
        super().__init__(problem, forecaster, optimizer)

    def train(self, train_data, **kwargs):
        """
        Train the forecaster and optimizer using the provided training data.

        Args:
            train_data: The training data for the forecaster and optimizer.
            **kwargs: Additional keyword arguments for training.
        Returns:
            self: The trained policy.
        """
        pass