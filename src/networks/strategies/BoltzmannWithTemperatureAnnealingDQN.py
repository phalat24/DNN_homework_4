from src.networks.strategies.BoltzmannDQN import BoltzmannDQN


class BoltzmannWithTemperatureAnnealingDQN(BoltzmannDQN):
  def __init__(self, args):
    self.start_temparature = 0.25 # investigate sensitivity
    super(BoltzmannWithTemperatureAnnealingDQN, self).__init__(args)
    self.temperature = self.start_temparature
    self.final_temperature = 3.0 # investigate sensitivity
    self.temperature_anneal_steps = 30000
    self.annealing = True

  def anneal(self, step):
    """Anneal temperature linearly over time.

    Args:
      step: current global training step.
    """
    effective_step = self.get_effective_step(step)
    fraction = min(float(effective_step) / self.temperature_anneal_steps, 1.0)

    self.temperature = self.start_temparature + fraction * (self.final_temperature - self.start_temparature)

  def reset(self):
    super(BoltzmannWithTemperatureAnnealingDQN, self).reset()
    self.temperature = self.start_temparature