import numpy as np

from src.execution.Trainer import Trainer
from src.networks.DQN import DQN


class TwoHalvesTrainer(Trainer):
    def __init__(self, train_seed: int):
        super(TwoHalvesTrainer, self).__init__(train_seed)

    def train_two_halfs_dqn(self, dqn1: DQN, dqn2: DQN):
        self.set_seed(self.train_seed)
        dqn1.reset()

        result_mean1, result_std1 = dqn1.train()

        dqn2.copy_reference(dqn1)

        result_mean2, result_std2 = dqn2.train()

        combined_mean = np.concatenate((result_mean1, result_mean2))
        combined_std = np.concatenate((result_std1, result_std2))
        print(combined_mean)
        return combined_mean, combined_std

    def train_two_halfs_hyperparameter_sweep(
        self,
        dqn1: DQN,
        dqn2: DQN,
        hyperparameter_list: list,
    ):
        """Run hyperparameter sweep for two-halves training.

        Applies each set of hyperparameters to the arguments of BOTH DQNs.
        """
        all_results = []
        best_reward = -float('inf')
        best_hyperparams = None

        for hyperparams in hyperparameter_list:
            print(f"Training with hyperparameters: {hyperparams}")

            # Apply parameters to both DQNs
            for param, value in hyperparams.items():
                setattr(dqn1.args, param, value)
                setattr(dqn2.args, param, value)

            result_mean, result_std = self.train_two_halfs_dqn(dqn1, dqn2)

            final_reward = result_mean[-1] if len(result_mean) > 0 else -float('inf')
            if final_reward > best_reward:
                best_reward = final_reward
                best_hyperparams = hyperparams

            all_results.append({
                "hyperparameters": hyperparams,
                "eval_means": result_mean,
                "eval_stds": result_std,
            })

        return all_results, best_hyperparams
