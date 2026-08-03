"""Defines Environment class for DecisionKit."""


from abc import ABC, abstractmethod
from typing import Mapping
from numpy import ndarray
from decisionkit.policies.base.policy import Policy

StateValues = int | float | str | bool | ndarray
ActionValues = int | float | str | bool | ndarray
States = Mapping[str, StateValues]
Actions = Mapping[str, ActionValues]
RewardValue = float
Reward = RewardValue | Mapping[str, RewardValue] # can be multi-objective, hence the Mapping type


class TransitionFunction(ABC):
    @abstractmethod
    def compute_transition(self, states: States, action: Actions) -> States:
        """
        Compute the next states based on the current states and action.

        Args:
            states: The current states of the environment.
            action: The action taken in the environment.

        Returns:
            next_states: The resulting states after applying the action.
        """
        pass

    def __call__(self, states: States, action: Actions) -> States:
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
    def compute_reward(self, states: States, action: Actions) -> Reward:
        """
        Compute the reward based on the current states and action.

        Args:
            states: The current states of the environment.
            action: The action taken in the environment.

        Returns:
            reward: The computed reward.
        """
        pass
    def __call__(self, states:States, action:Actions)-> Reward:
        return self.compute_reward(states, action)

class Simulator(ABC):
    """
    Abstract base class for environments.
    """

    def __init__(self, simulation_data, 
                 reward: RewardFunction, 
                 transition: TransitionFunction, 
                 context_update_fn: ContextUpdateFunction = None):
        """
        Initialize the environment with a reward function, transition function, and optional initial states and context.

        Args:
            reward (RewardFunction): The reward function for the environment.
            transition (TransitionFunction): The transition function for the environment.
            initial_states (dict): Optional initial states for the environment.
            initial_context (dict): Optional initial context for the environment.
        """
        self.simulation_data = simulation_data
        self.reward = reward
        self.transition = transition
        self.context_update_fn = context_update_fn

    @abstractmethod
    def reset(self):
        """
        Reset the environment to an initial state and return the initial observation.
        """
        self.states = self.initial_states if hasattr(self, 'initial_states') else {}
        self.context = self.initial_context if hasattr(self, 'initial_context') else {}

    def initialize(self, initial_states: dict = None, initial_context: dict = None):
        """
        Initialize the environment with optional initial states and context.

        Args:
            initial_states (dict): Optional initial states for the environment.
            initial_context (dict): Optional initial context for the environment.
        """
        if initial_states is not None:
            self.initial_states = initial_states
        if initial_context is not None:
            self.initial_context = initial_context

    def simulate(self, policy: Policy, max_episodes:int = None, initial_states: dict = None, initial_context: dict = None):
        if initial_states is not None or initial_context is not None:
            self.initialize(initial_states, initial_context)
        if max_episodes is None:
            max_episodes = len(self.simulation_data)
        num_episodes = 0
        actions = []
        rewards = []
        observations = []
        states_list = []

        for observation in self.simulation_data:
            if num_episodes >= max_episodes:
                break
            action = policy.decide(self.context, self.states)
            next_states = self.transition(self.states, action)
            period_reward = self.reward(next_states, action)
            done = self.is_done(next_states)
            self.states = next_states
            num_episodes += 1
            if policy.should_retrain(iteration=num_episodes):
                policy.retrain(self.context, self.states)

            self.context = self.context_update_fn(self.context, observation)

            actions.append(action)
            rewards.append(period_reward)
            observations.append(observation)
            states_list.append(self.states)

        return {"actions": actions, "rewards": rewards, "observations": observations, "states_list": states_list}           


    def __call__(self, policy: Policy, max_episodes:int = None, initial_states: dict = None, initial_context: dict = None):
        return self.simulate(policy, max_episodes, initial_states, initial_context)