from typing import Callable
class Expression:
    """ From a function description build its graph representation and evaluate it given a context. """
    def __init__(self, expression: Callable[[dict], any]):
        self.expression = expression

    def evaluate(self, context: dict):
        return self.expression(context)
    