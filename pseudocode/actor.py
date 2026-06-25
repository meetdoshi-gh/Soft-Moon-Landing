"""
actor.py — Stochastic Actor Network (Squashed Gaussian Policy)
Soft Actor-Critic implementation skeleton

Abstraction level: structural skeleton — conveys architectural design,
output semantics, and sampling strategy. Implementation details omitted.
"""

from typing import Tuple


class PolicyNetwork:
    """
    Parameterized stochastic policy π(a|s; φ) for continuous action spaces.

    Architecture: feedforward network with a shared trunk and two separate
    output heads — one for the action distribution mean, one for log-standard
    deviation. Both heads are trained jointly.

    Output: a squashed Gaussian distribution over actions, bounded to the
    environment's action range via an invertible tanh transformation.

    Key design decisions:
    - Shared trunk: both mean and log-std condition on the same representation,
      allowing the network to couple uncertainty estimates with action values.
    - Two-head output: mean and log-std are independent linear projections from
      the shared representation, allowing them to vary independently.
    - Log-std clamping: prevents extreme variance values during early training
      that would cause numerical instability in log-probability computation.
    - Separate infer() method: switches to deterministic (greedy) mode for
      evaluation without sampling noise, enabling fair comparison to training.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        action_bounds: tuple,
        hidden_dims: tuple,
    ):
        """
        Build shared backbone plus mean and log-std output heads.

        Args:
            state_dim:    Dimensionality of the observation vector. (8 for LunarLander)
            action_dim:   Number of continuous action dimensions. (2 for LunarLander)
            action_bounds: (action_min, action_max) for rescaling squashed outputs.
            hidden_dims:  Tuple of hidden layer widths for each hidden layer.
        """
        ...

    def forward(self, state) -> Tuple:
        """
        Compute distribution parameters from the input state.

        Args:
            state: Observation tensor of shape (batch, state_dim).

        Returns:
            mean:    Action distribution mean, shape (batch, action_dim).
            log_std: Log standard deviation, clamped to [LOG_STD_MIN, LOG_STD_MAX]
                     to prevent extreme variance during early training. Clamped to a numerically safe range.
        """
        ...

    def sample_with_logprob(self, state) -> Tuple:
        """
        Sample an action using the reparameterization trick and compute the
        corrected log-probability of the squashed sample.

        Sampling procedure:
            1. Compute (mean, log_std) via forward().
            2. Sample noise ε ∼ N(0, I) independently.
            3. Form pre-squash action: u = mean + std ⊙ ε.
            4. Apply tanh squashing: tanh_action = tanh(u).
            5. Rescale to environment action bounds.
            6. Correct log-probability for the squashing Jacobian:
                   log π(a|s) = log N(u | mean, std) − Σᵢ log(1 − tanh²(uᵢ) + ε)
               The additive ε inside the log prevents NaN when |tanh(u)| → 1.

        The reparameterization trick (step 2-3) ensures gradients flow through
        mean and std to policy parameters φ, even though the sample involves
        a stochastic operation.

        Args:
            state: Observation tensor.

        Returns:
            action:   Bounded action tensor, shape (batch, action_dim).
            log_prob: Squashing-corrected log-probability, shape (batch, 1).
                      Used in: actor loss, entropy coefficient update, TD target.
        """
        ...

    def infer(self, state):
        """
        Deterministic (greedy) action selection for evaluation.

        Uses the distribution mean directly instead of sampling:
            a = rescale(tanh(mean(s)))

        No log-probability is computed — this mode is for deployment only.
        Greedy policy is strictly more demanding than stochastic: it cannot
        rely on favorable random draws to exceed the success threshold.

        Args:
            state: Observation tensor.

        Returns:
            action: Deterministic action tensor, shape (batch, action_dim).
        """
        ...
