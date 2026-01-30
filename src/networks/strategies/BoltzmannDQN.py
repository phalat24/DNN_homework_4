from sympy.printing.pytorch import torch

from src.networks.DQN import DQN


class BoltzmannDQN(DQN):
  def __init__(self, args):
    super(BoltzmannDQN, self).__init__(args)
    self.temperature = 1.0 # investigate sensitivity

  def explore(self, states):
    with torch.no_grad():
      action_probs = torch.softmax(self.q_net(states) / self.temperature, dim=-1)

    dist = torch.distributions.Categorical(action_probs)
    return dist.sample().cpu().numpy()

  def reset(self):
    super(BoltzmannDQN, self).reset()
    if hasattr(self.args, "temperature"):
        self.temperature = float(self.args.temperature)
