from typing import Any
from src.networks.strategies.EpsilonGreedyDQN import EpsilonGreedyDQN


class EpsilonGreedyWithAnnealingDQN(EpsilonGreedyDQN):
    def __init__(self, args: Any) -> None:
        self.start_epsilon = 1.0
        super(EpsilonGreedyWithAnnealingDQN, self).__init__(args)
        self.epsilon = self.start_epsilon
        self.final_epsilon = 0.1  # Target minimum exploration rate
        self.annealing = True
        self.anneal_steps = 30000  # Number of steps over which to decay

    def anneal(self, step: int) -> None:
        """Linearly decrease epsilon from start_epsilon to final_epsilon.

        The decay only begins after `self.args.init_steps` have passed.
        Before that, epsilon remains at `self.start_epsilon`.

        Args:
            step: The current global training step.
        """

        fraction = min(float(self.get_effective_step(step)) / self.anneal_steps, 1.0)
        self.epsilon = self.start_epsilon + fraction * (self.final_epsilon - self.start_epsilon)

    def reset(self) -> None:
        """Reset the agent's network and exploration rate to start values."""
        super(EpsilonGreedyWithAnnealingDQN, self).reset()

        # Reload parameters from args to support hyperparameter sweeps
        if hasattr(self.args, "start_epsilon"):
            self.start_epsilon = float(self.args.start_epsilon)
        if hasattr(self.args, "final_epsilon"):
            self.final_epsilon = float(self.args.final_epsilon)
        if hasattr(self.args, "anneal_steps"):
            self.anneal_steps = int(self.args.anneal_steps)

        self.epsilon = self.start_epsilon
