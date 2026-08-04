"""Simulation utilities for policy rollouts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from decisionkit.policies.base.policy import Policy
from decisionkit.problem import MultiStageProblem
from decisionkit.utils import Decisions, Reward, States



class TransitionFunction(ABC):
    @abstractmethod
    def compute_transition(self, states: States, action: Decisions) -> States:
        """
        Compute the next states based on the current states and action.

        Args:
            states: The current states of the environment.
            action: The action taken in the environment.

        Returns:
            next_states: The resulting states after applying the action.
        """
        pass

    def __call__(self, states: States, action: Decisions) -> States:
        return self.compute_transition(states, action)


class ContextUpdateFunction(ABC):
    @abstractmethod
    def compute_context_update(self, context: dict, observation) -> dict:
        """
        Compute the updated context based on the current context, states, and action.

        Args:
            context: The current context of the environment.
            states: The current states of the environment.
            action: The action taken in the environment.

        Returns:
            updated_context: The resulting context after applying the action.
        """
        for k, v in context.items():
            if k in observation:
                v.append(observation[k])
        return context

    def __call__(self, context: dict, observation) -> dict:
        return self.compute_context_update(context, observation)

class RewardFunction(ABC):
    @abstractmethod
    def compute_reward(self, states: States, action: Decisions) -> Reward:
        """
        Compute the reward based on the current states and action.

        Args:
            states: The current states of the environment.
            action: The action taken in the environment.

        Returns:
            reward: The computed reward.
        """
        pass
    def __call__(self, states:States, action:Decisions)-> Reward:
        return self.compute_reward(states, action)

class _IdentityContextUpdate(ContextUpdateFunction):
    def compute_context_update(self, context: dict, observation) -> dict:
        updated = dict(context)
        if isinstance(observation, dict):
            updated.update(observation)
        return updated


class Simulator:
    """Simulate policy rollouts for a :class:`MultiStageProblem`."""

    def __init__(
        self,
        problem: MultiStageProblem,
        simulation_data: list[dict[str, Any]] | None = None,
        context_update_fn: ContextUpdateFunction | None = None,
    ):
        self.problem = problem
        self.simulation_data = simulation_data or []
        self.context_update_fn = context_update_fn or _IdentityContextUpdate()
        self.states: dict[str, Any] = {}
        self.context: dict[str, Any] = {}

    def reset(
        self,
        initial_states: dict[str, Any] | None = None,
        initial_context: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        self.states = dict(initial_states or {})
        self.context = dict(initial_context or {})
        return self.states, self.context

    def initialize(
        self,
        initial_states: dict[str, Any] | None = None,
        initial_context: dict[str, Any] | None = None,
    ) -> None:
        self.reset(initial_states=initial_states, initial_context=initial_context)

    def _call_dynamics(
        self,
        states: dict[str, Any],
        action: Decisions,
        context: dict[str, Any],
        t: int,
    ) -> dict[str, Any]:
        dynamics = getattr(self.problem, "dynamics", None)
        if dynamics is not None:
            if hasattr(dynamics, "step") and callable(dynamics.step):
                return dynamics.step(t=t, state=states, action=action, context=context)
            if callable(dynamics):
                try:
                    return dynamics(t=t, state=states, action=action, context=context)
                except TypeError:
                    pass
                try:
                    return dynamics(state=states, action=action, context=context)
                except TypeError:
                    return dynamics(states, action, context)
            merged_context = {**context, **states, **dict(action)}
            return dynamics.evaluate(merged_context)

        dynamic_constraints = getattr(self.problem, "state_dynamics_constraints", [])
        if not dynamic_constraints:
            raise ValueError("No dynamics available: define state dynamics with State.set_dynamics(...).")

        merged_context = {**context, **states, **dict(action)}
        next_states = dict(states)
        for constraint in dynamic_constraints:
            if constraint.op != "==":
                continue

            target_expr = None
            update_expr = None
            if getattr(constraint.left_expr, "is_state", False):
                target_expr = constraint.left_expr
                update_expr = constraint.right_expr
            elif getattr(constraint.right_expr, "is_state", False):
                target_expr = constraint.right_expr
                update_expr = constraint.left_expr

            if target_expr is None or not hasattr(target_expr, "name"):
                continue

            next_states[target_expr.name] = update_expr.evaluate(merged_context)

        return next_states

    def _call_stage_cost(
        self,
        states: dict[str, Any],
        action: Decisions,
        context: dict[str, Any],
    ) -> float:
        stage_cost = self.problem.stage_cost
        if hasattr(stage_cost, "expression"):
            merged_context = {**context, **states, **dict(action)}
            return float(stage_cost.expression.evaluate(merged_context))
        if callable(stage_cost):
            try:
                value = stage_cost(state=states, action=action, context=context)
            except TypeError:
                value = stage_cost(states, action, context)
            return float(value)
        merged_context = {**context, **states, **dict(action)}
        return float(stage_cost.evaluate(merged_context))

    def _call_final_cost(self, states: dict[str, Any], context: dict[str, Any]) -> float:
        final_cost = self.problem.final_cost
        if final_cost is None:
            return 0.0
        if hasattr(final_cost, "expression"):
            merged_context = {**context, **states}
            return float(final_cost.expression.evaluate(merged_context))
        if callable(final_cost):
            try:
                return float(final_cost(state=states, context=context))
            except TypeError:
                try:
                    return float(final_cost(states))
                except TypeError:
                    return float(final_cost(states, context))
        merged_context = {**context, **states}
        return float(final_cost.evaluate(merged_context))

    def _constraint_satisfied(
        self,
        constraint: Any,
        states: dict[str, Any],
        action: Decisions,
        context: dict[str, Any],
    ) -> bool:
        if hasattr(constraint, "is_satisfied"):
            merged_context = {**context, **states, **dict(action)}
            return bool(constraint.is_satisfied(merged_context))
        if callable(constraint):
            try:
                return bool(constraint(state=states, action=action, context=context))
            except TypeError:
                try:
                    return bool(constraint(states, action, context))
                except TypeError:
                    return bool(constraint(states, action))
        raise TypeError(f"Unsupported constraint type: {type(constraint)}")

    def is_done(self, step_count: int, max_episodes: int | None) -> bool:
        if self.problem.horizon is not None and step_count >= int(self.problem.horizon):
            return True
        if max_episodes is not None and step_count >= max_episodes:
            return True
        return False

    def simulate(
        self,
        policy: Policy,
        test_data: list[dict[str, Any]] | None = None,
        max_episodes: int | None = None,
        initial_states: dict[str, Any] | None = None,
        initial_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        rollout_data = self.simulation_data if test_data is None else test_data
        if max_episodes is None:
            max_episodes = len(rollout_data)

        self.reset(initial_states=initial_states, initial_context=initial_context)

        actions = []
        rewards = []
        observations = []
        states_list = []

        step = 0
        for observation in rollout_data:
            if self.is_done(step, max_episodes):
                break

            self.context = self.context_update_fn(self.context, observation)
            action = policy.decide(self.context, self.states)

            for constraint in self.problem.constraints or []:
                if not self._constraint_satisfied(constraint, self.states, action, self.context):
                    raise ValueError("Policy action violated problem constraints.")

            next_states = self._call_dynamics(self.states, action, self.context, step)
            period_reward = self._call_stage_cost(next_states, action, self.context)
            self.states = dict(next_states)
            step += 1

            should_retrain = getattr(policy, "should_retrain", None)
            retrain = getattr(policy, "retrain", None)
            if callable(should_retrain) and callable(retrain) and should_retrain(iteration=step):
                retrain(self.context, self.states)

            actions.append(action)
            rewards.append(period_reward)
            observations.append(observation)
            states_list.append(dict(self.states))

        if states_list:
            rewards.append(self._call_final_cost(states_list[-1], self.context))

        return {
            "actions": actions,
            "rewards": rewards,
            "observations": observations,
            "states_list": states_list,
            "total_reward": float(sum(rewards)),
        }

    def __call__(
        self,
        policy: Policy,
        test_data: list[dict[str, Any]] | None = None,
        max_episodes: int | None = None,
        initial_states: dict[str, Any] | None = None,
        initial_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.simulate(policy, test_data, max_episodes, initial_states, initial_context)