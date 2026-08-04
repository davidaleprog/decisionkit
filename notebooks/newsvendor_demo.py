"""Simple multistep newsvendor demo built with DecisionKit environment tools.

Run:
    uv run python notebooks/newsvendor_demo.py
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from decisionkit.environment.environment import (
    Decisions,
    Environment,
    Reward,
    RewardFunction,
    States,
    TransitionFunction,
)


@dataclass
class NewsvendorConfig:
    horizon: int = 10
    demand_lambda: float = 20.0
    unit_price: float = 9.0
    unit_cost: float = 4.0
    holding_cost: float = 1.0
    stockout_cost: float = 2.0
    initial_inventory: int = 0
    seed: int = 42


class NewsvendorTransition(TransitionFunction):
    """Stochastic inventory transition using Poisson demand."""

    def __init__(self, cfg: NewsvendorConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

    def compute_transition(self, states: States, action: Decisions) -> States:
        t = int(states["t"])
        inventory = int(states["inventory"])
        order_qty = int(action["order_qty"])

        available = inventory + order_qty
        demand = int(self.rng.poisson(self.cfg.demand_lambda))
        sales = min(available, demand)
        lost_sales = max(demand - available, 0)
        ending_inventory = max(available - demand, 0)

        return {
            "t": t + 1,
            "inventory": ending_inventory,
            "demand": demand,
            "sales": sales,
            "lost_sales": lost_sales,
            "available": available,
        }


class NewsvendorReward(RewardFunction):
    """Single-objective period reward for the newsvendor."""

    def __init__(self, cfg: NewsvendorConfig):
        self.cfg = cfg

    def compute_reward(self, states: States, action: Decisions) -> Reward:
        order_qty = int(action["order_qty"])
        sales = int(states["sales"])
        ending_inventory = int(states["inventory"])
        lost_sales = int(states["lost_sales"])

        revenue = self.cfg.unit_price * sales
        purchase = self.cfg.unit_cost * order_qty
        holding = self.cfg.holding_cost * ending_inventory
        stockout = self.cfg.stockout_cost * lost_sales

        return float(revenue - purchase - holding - stockout)


class MultiStepNewsvendorEnv(Environment):
    """Minimal multistep environment wrapper for the newsvendor problem."""

    def __init__(self, cfg: NewsvendorConfig):
        self.cfg = cfg
        transition = NewsvendorTransition(cfg)
        reward = NewsvendorReward(cfg)
        super().__init__(reward=reward, transition=transition)

    def reset(self) -> States:
        self.states = {
            "t": 0,
            "inventory": int(self.cfg.initial_inventory),
            "demand": 0,
            "sales": 0,
            "lost_sales": 0,
            "available": int(self.cfg.initial_inventory),
        }
        return self.states

    def step(self, action: Decisions):
        next_states = self.transition(self.states, action)
        period_reward = self.reward(next_states, action)
        done = int(next_states["t"]) >= self.cfg.horizon

        self.states = next_states
        info: dict[str, Any] = {
            "time": int(next_states["t"]),
            "inventory": int(next_states["inventory"]),
            "demand": int(next_states["demand"]),
            "lost_sales": int(next_states["lost_sales"]),
        }
        return next_states, period_reward, done, info


def base_stock_action(state: States, base_stock_level: int) -> Decisions:
    inventory = int(state["inventory"])
    order_qty = max(0, base_stock_level - inventory)
    return {"order_qty": order_qty}


def run_episode(env: MultiStepNewsvendorEnv, base_stock_level: int) -> float:
    state = env.reset()
    done = False
    total_reward = 0.0

    while not done:
        action = base_stock_action(state, base_stock_level)
        state, reward, done, _ = env.step(action)
        total_reward += float(reward)

    return total_reward


def evaluate_base_stock_levels(
    env: MultiStepNewsvendorEnv,
    candidate_levels: list[int],
    episodes_per_level: int,
) -> list[tuple[int, float]]:
    results: list[tuple[int, float]] = []
    for level in candidate_levels:
        episode_rewards = [run_episode(env, level) for _ in range(episodes_per_level)]
        results.append((level, float(np.mean(episode_rewards))))
    return results


def main() -> None:
    cfg = NewsvendorConfig()
    env = MultiStepNewsvendorEnv(cfg)

    candidates = list(range(0, 61, 5))
    summary = evaluate_base_stock_levels(
        env=env,
        candidate_levels=candidates,
        episodes_per_level=300,
    )

    best_level, best_avg_reward = max(summary, key=lambda x: x[1])

    print("Base-stock policy sweep (level -> average reward):")
    for level, avg_reward in summary:
        print(f"  S={level:2d} -> avg reward {avg_reward:8.2f}")

    print("\nBest policy:")
    print(f"  base-stock level S* = {best_level}")
    print(f"  average episode reward = {best_avg_reward:.2f}")

    # One sample trajectory so you can inspect period-by-period dynamics.
    print("\nSample trajectory with best policy:")
    state = env.reset()
    done = False
    period = 0
    total = 0.0
    while not done:
        action = base_stock_action(state, best_level)
        state, reward, done, info = env.step(action)
        period += 1
        total += reward
        print(
            "  "
            f"t={period:2d} "
            f"order={action['order_qty']:2d} "
            f"demand={info['demand']:2d} "
            f"inv_end={info['inventory']:2d} "
            f"lost={info['lost_sales']:2d} "
            f"reward={reward:7.2f}"
        )

    print(f"\nSample trajectory total reward: {total:.2f}")


if __name__ == "__main__":
    main()
