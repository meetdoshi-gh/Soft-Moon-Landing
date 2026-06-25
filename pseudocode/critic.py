"""
critic.py — Q-Value Networks (Clipped Double Q-Learning)
Soft Actor-Critic implementation skeleton

Abstraction level: structural skeleton — conveys architectural design
and dual-critic bias mitigation rationale. Implementation omitted.
"""


class QValueNetwork:
    """
    Parameterized state-action value function Q(s, a; θ).

    Architecture: feedforward network accepting concatenated (state, action)
    as input and producing a scalar Q-value estimate.

    SAC instantiates two independent copies of this class (Q₁, Q₂) with
    separate parameter sets θ¹ and θ². Corresponding soft target copies
    (Q̃₁, Q̃₂) with parameters θ̃¹ and θ̃² are maintained separately and
    updated via Polyak averaging after each gradient step.

    Design rationale — Clipped Double Q-Learning:
        Standard Q-learning suffers from overestimation bias because each
        bootstrap update uses the network's own maximum estimate as the target,
        compounding estimation errors. Using two independent critics and taking
        the minimum of their estimates statistically cancels the upward bias
        while introducing only a modest downward bias. This technique was
        introduced in TD3 and is preserved in SAC.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: tuple,
    ):
        """
        Build the Q-network: input is (state ‖ action), output is scalar.

        Args:
            state_dim:  Observation dimensionality. (8 for LunarLander)
            action_dim: Action dimensionality. (2 for LunarLander)
            hidden_dims: Tuple of hidden layer widths.
                         Input layer width: state_dim + action_dim.
        """
        ...

    def forward(self, state, action) -> float:
        """
        Estimate Q(s, a) by concatenating state and action before the first layer.

        Args:
            state:  Observation tensor, shape (batch, state_dim).
            action: Action tensor, shape (batch, action_dim).

        Returns:
            q_value: Scalar Q-estimate, shape (batch, 1).
        """
        ...


class SoftTargetUpdater:
    """
    Polyak averaging utility for soft target network updates.

    Maintains frozen copies of the online critics (target networks) that
    are updated as an exponential moving average of the online parameters.
    Target networks provide stable regression targets for the critic loss,
    preventing the training objective from shifting every gradient step.

    Update rule applied after every gradient step:
        θ̃ⁱ ← τ θⁱ + (1 − τ) θ̃ⁱ,   i = 1, 2

    Design rationale: τ controls the lag between the online critic and its
    target. Too high (τ → 1): target is as volatile as the online critic,
    removing any stabilization benefit. Too low (τ → 0): target lags so far
    behind that the critics learn from severely outdated Q-estimates. The
    the chosen τ value was determined empirically to balance target stability
    vs. tracking speed for this environment's update frequency.
    """

    def __init__(self, tau: float):
        """
        Args:
            tau: Polyak averaging constant (fraction of online parameters blended
                 into the target at each step). Chosen via ablation study.
        """
        self.tau = tau

    def update(self, online_network, target_network) -> None:
        """
        Apply one Polyak averaging step: target ← τ·online + (1−τ)·target.

        Called once per gradient update step, after critic parameters
        have been updated. Applied to both critic pairs independently.

        Args:
            online_network: The network whose parameters were just updated.
            target_network: The frozen copy to be softly updated.
        """
        ...
