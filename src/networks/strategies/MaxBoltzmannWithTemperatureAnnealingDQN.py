from typing import Any
from src.networks.strategies.MaxBoltzmannDQN import MaxBoltzmannDQN


class MaxBoltzmannWithTemperatureAnnealingDQN(MaxBoltzmannDQN):
  """Max-Boltzmann strategy with linear temperature annealing.

  Inherits from `MaxBoltzmannDQN` which in turn inherits from `EpsilonGreedyWithAnnealingDQN`.
  """
  def __init__(self, args: Any) -> None:
    self.start_temparature = 0.025 # investigate sensitivity
    super(MaxBoltzmannWithTemperatureAnnealingDQN, self).__init__(args)
    self.temperature = self.start_temparature
    self.final_temperature = 0.3 # investigate sensitivity
    self.temperature_anneal_steps = 30000
    self.annealing = True

  def anneal(self, step: int) -> None:
    """Anneal both epsilon (via super) and temperature.

    Args:
      step: current global training step.
    """
    super(MaxBoltzmannWithTemperatureAnnealingDQN, self).anneal(step)
    effective_step = self.get_effective_step(step)
    fraction = min(float(effective_step) / self.temperature_anneal_steps, 1.0)

    self.temperature = self.start_temparature + fraction * (self.final_temperature - self.start_temparature)

  def reset(self) -> None:
    """Reset strategy state."""
    super(MaxBoltzmannWithTemperatureAnnealingDQN, self).reset()
    self.temperature = self.start_temparature