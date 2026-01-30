import numpy as np
import torch
from typing import Any, Deque
from collections import deque

from src.networks.strategies.EpsilonGreedyWithAnnealingDQN import EpsilonGreedyWithAnnealingDQN


class AdaptiveExplorationDQN(EpsilonGreedyWithAnnealingDQN):
    """
    Adaptive Epsilon-Greedy Strategy.

    Combines standard epsilon annealing with a performance-based mechanism.
    If the TD loss stagnates (stops improving), we boost exploration (increase epsilon).
    If the loss decreases (improves), we allow epsilon to decay normally.

    Attributes:
        loss_window_size: Number of steps to track for calculating loss trend.
        bonus_increment: How much to increase epsilon when stuck.
        bonus_decay: Multiplier to decay the bonus when improving (e.g., 0.999).
        min_improvement_frac: Minimum relative loss decrease (percentage) required to count as "improving".
    """

    def __init__(self, args: Any) -> None:
        self.loss_window_size = 100
        self.bonus_increment = 0.01
        self.bonus_decay = 0.995
        self.min_improvement_frac = 0.03
        self.check_frequency = 1000

        self.loss_history: Deque[float] = deque(maxlen=self.loss_window_size)
        self.exploration_bonus = 0.0
        self.steps_since_last_check = 0

        super(AdaptiveExplorationDQN, self).__init__(args)

    def reset(self) -> None:
        super(AdaptiveExplorationDQN, self).reset()

        # Load params from args if available (for hyperparameter sweep)
        if hasattr(self.args, "loss_window_size"): self.loss_window_size = int(self.args.loss_window_size)
        if hasattr(self.args, "bonus_increment"): self.bonus_increment = float(self.args.bonus_increment)
        if hasattr(self.args, "bonus_decay"): self.bonus_decay = float(self.args.bonus_decay)
        if hasattr(self.args, "min_improvement_frac"): self.min_improvement_frac = float(self.args.min_improvement_frac)
        if hasattr(self.args, "check_frequency"): self.check_frequency = int(self.args.check_frequency)

        # Re-initialize state (clears history and updates maxlen if needed)
        self.loss_history = deque(maxlen=self.loss_window_size)
        self.exploration_bonus = 0.0
        self.steps_since_last_check = 0

    def anneal(self, step: int) -> None:
        # 1. Apply standard annealing to base epsilon
        super(AdaptiveExplorationDQN, self).anneal(step)

        # 2. Add Adaptive Bonus
        # effective_epsilon = base_epsilon + bonus
        self.epsilon = min(1.0, self.epsilon + self.exploration_bonus)

    def update(self) -> None:
        # Use parent class update which now stores self.last_loss
        super(AdaptiveExplorationDQN, self).update()

        # --- Adaptive Exploration Logic ---
        current_loss = self.last_loss
        self.loss_history.append(current_loss)
        self.steps_since_last_check += 1

        # Only check trend if we have a full window and check frequency is met
        if len(self.loss_history) == self.loss_window_size and self.steps_since_last_check >= self.check_frequency:
            self.steps_since_last_check = 0

            # Compare first half vs second half of the window
            mid = self.loss_window_size // 2
            losses = list(self.loss_history)

            avg_first_half = np.mean(losses[:mid])
            avg_second_half = np.mean(losses[mid:])

            # Relative improvement calculation
            if abs(avg_first_half) > 1e-9:
                relative_improvement = (avg_first_half - avg_second_half) / avg_first_half
            else:
                relative_improvement = 0.0

            print(f"[AdaptiveDQN] Avg Loss 1st Half: {avg_first_half:.6f}, 2nd Half: {avg_second_half:.6f}, Rel Improv: {relative_improvement:.6f}")

            if relative_improvement < self.min_improvement_frac:
                # Loss stuck or increasing -> Boost exploration
                self.exploration_bonus += self.bonus_increment
                print(f"[AdaptiveDQN] Stagnation. Bonus += {self.bonus_increment}")
            else:
                # Loss is improving -> Decay the bonus
                self.exploration_bonus *= self.bonus_decay
                print(f"[AdaptiveDQN] Improving. Bonus *= {self.bonus_decay}")

            # Clip bonus to reasonable range
            self.exploration_bonus = min(0.5, max(0.0, self.exploration_bonus))
            self.exploration_bonus = round(self.exploration_bonus, 4)
            print(f"[AdaptiveDQN] New Exploration Bonus: {self.exploration_bonus}")
            print(f"[AdaptiveDQN] Current Total Epsilon: {self.epsilon:.4f}")
