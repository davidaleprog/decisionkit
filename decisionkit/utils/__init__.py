"""Shared utility helpers."""

from numpy import ndarray

from typing import Mapping
StateValues = int | float | str | bool | ndarray
DecisionValues = int | float | str | bool | ndarray
States = Mapping[str, StateValues]
Decisions = Mapping[str, DecisionValues]
RewardValue = float
Reward = RewardValue | Mapping[str, RewardValue] # can be multi-objective, hence the Mapping type
RewardFunction = callable