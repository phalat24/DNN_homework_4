import torch

from src.parseArgs.ParseArgs import parse_args


class QNetwork(torch.nn.Module):
  """Simple MLP Q-network mapping state vectors to action-value logits.

  Expected shapes:
    - Input `x` to `forward`: tensor of shape (..., state_dim).
      The network returns a tensor of shape (..., action_dim) with Q-values per action.
  """
  def __init__(self, args: parse_args):
    super(QNetwork, self).__init__()
    self.layer_1 = torch.nn.Linear(args.state_dim, args.hidden_dim)
    self.layer_2 = torch.nn.Linear(args.hidden_dim, args.hidden_dim)
    self.layer_3 = torch.nn.Linear(args.hidden_dim, args.action_dim)
    self.relu = torch.nn.ReLU()

    self.layer_1.apply(QNetwork.weight_init)
    self.layer_2.apply(QNetwork.weight_init)
    self.layer_3.apply(QNetwork.weight_init)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """Forward pass.

    Args:
      x: input tensor with shape (..., state_dim)
    Returns:
      Tensor with shape (..., action_dim) containing Q-values per action.
    """
    x = self.relu(self.layer_1(x))
    x = self.relu(self.layer_2(x))
    x = self.layer_3(x)

    return x

  @staticmethod
  def weight_init(model):
    """Apply orthogonal weight init and zero biases to a Linear layer.

    Expects `model` to have `weight` and `bias` attributes (e.g., nn.Linear).
    """
    torch.nn.init.orthogonal_(model.weight.data)
    model.bias.data.fill_(0.0)