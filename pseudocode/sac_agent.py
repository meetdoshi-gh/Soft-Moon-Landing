"""
sac_agent.py — SAC Training Module (PyTorch Lightning structure)
Soft Actor-Critic implementation skeleton

Abstraction level: structural skeleton — conveys update ordering,
optimizer coupling, and loss computation structure. Details omitted.
"""

from actor import PolicyNetwork
from critic import QValueNetwork, SoftTargetUpdater
from replay_buffer import ReplayBuffer, ReplayDataset


class SACAgent:
    """
    Soft Actor-Critic training module.

    Owns all five SAC subsystems: actor (PolicyNetwork), two critics
    (QValueNetwork ×2), two soft target critics (QValueNetwork ×2),
    and the automatic entropy coefficient controller (log_alpha parameter).

    Uses automatic_optimization=False (Lightning) to manually control
    the update ordering — α must update before critics, critics before
    actor, targets last. This ordering is not arbitrary: the updated α
    is needed for the current batch's TD target computation.

    Training loop structure (per gradient step):
        1. α Update   — uses current log_prob from actor; updates log_alpha
        2. Critic Update — uses updated α; updates θ¹, θ²
        3. Actor Update  — uses updated Q-estimates; updates φ
        4. Target Update — applies Polyak averaging to θ̃¹, θ̃²

    Hyperparameters were determined via systematic ablation study (see project report).
        Key parameters include: discount factor, Polyak averaging constant,
        actor/critic learning rates, batch size, buffer capacity, and target entropy.
        Target entropy is set per the SAC paper convention: −dim(𝒜).
    """

    def __init__(
        self,
        env,
        gamma: float,
        tau: float,
        actor_lr: float,
        critic_lr: float,
        batch_size: int,
        buffer_capacity: int,
        target_entropy: float,
        initial_alpha: float,
    ):
        """
        Instantiate all networks, optimizers, and the replay buffer.

        Actor and α share the same optimizer (same learning rate, intentional
        coupling so entropy decay rate tracks actor convergence rate).
        """
        ...
        self.actor = PolicyNetwork(...)
        self.critic1 = QValueNetwork(...)
        self.critic2 = QValueNetwork(...)
        self.critic1_target = QValueNetwork(...)   # frozen copy of critic1
        self.critic2_target = QValueNetwork(...)   # frozen copy of critic2
        self.target_updater = SoftTargetUpdater(tau)
        self.replay_buffer = ReplayBuffer(buffer_capacity)

        # log_alpha is a learnable scalar; α = exp(log_alpha)
        # Maintained in log-space to prevent α from going negative.
        self.log_alpha = ...     # nn.Parameter, initialized to log(initial_alpha)

    def collect_experience(self, n_steps: int) -> None:
        """
        Interact with the environment for n_steps, storing transitions in the
        replay buffer.

        During warmup: actions are random (no policy inference).
        During training: actions sampled from the current stochastic actor.
        Terminal transitions are stored with done=True; the done flag masks
        the bootstrap term in the TD target so terminal transitions do not
        propagate future value estimates.

        Args:
            n_steps: Number of environment steps to collect this epoch.
        """
        ...

    def update_alpha(self, log_probs) -> float:
        """
        Step 1 of the per-batch update — entropy coefficient.

        Compute the entropy loss and gradient-update log_alpha:
            L(α) = −𝔼[α · (target_entropy + log π(â|s))]

        When entropy > target_entropy, α decreases (less exploration pressure).
        When entropy < target_entropy, α increases (restores exploration pressure).

        Args:
            log_probs: Log-probabilities of actions sampled from the current actor,
                       shape (batch, 1). Computed fresh (not from replay buffer).

        Returns:
            alpha_loss: Scalar loss value for logging.
        """
        ...

    def update_critics(self, batch, alpha) -> float:
        """
        Step 2 of the per-batch update — both Q-networks.

        Compute the soft TD target using the CURRENT α (updated in Step 1):
            target_SAC = r + γ · (1 − done) · [min(Q̃₁, Q̃₂)(s', â') − α · log π(â'|s')]

        Compute smooth L1 loss for each critic against target_SAC.
        Update both critic parameter sets (θ¹, θ²) jointly with gradient clipping
        (with a fixed max-norm threshold) before the parameter step.

        Note: target networks (θ̃¹, θ̃²) are NOT updated here — that happens in Step 4.

        Args:
            batch: Mini-batch of transitions (s, a, r, s', done).
            alpha: Current entropy coefficient (scalar, detached from α graph).

        Returns:
            critic_loss: Total critic loss (L_Q₁ + L_Q₂) for logging.
        """
        ...

    def update_actor(self, batch, alpha) -> float:
        """
        Step 3 of the per-batch update — policy network.

        Resample actions from the current actor (NOT from the replay buffer —
        replay buffer stores OLD actions that are off-policy for the actor loss).
        Compute actor loss:
            L_π(φ) = 𝔼[α · log π(â|s) − min(Q₁, Q₂)(s, â)]

        Apply gradient clipping before the parameter step.

        Args:
            batch: Mini-batch of transitions (states used, actions resampled).
            alpha: Current entropy coefficient.

        Returns:
            actor_loss: Scalar actor loss for logging.
        """
        ...

    def update_targets(self) -> None:
        """
        Step 4 of the per-batch update — soft target network update.

        Apply Polyak averaging to both target critic networks:
            θ̃ⁱ ← τ θⁱ + (1 − τ) θ̃ⁱ,   i = 1, 2

        Called last — after critic parameters have been updated — so the
        target moves toward the freshly updated online critic values.
        """
        self.target_updater.update(self.critic1, self.critic1_target)
        self.target_updater.update(self.critic2, self.critic2_target)

    def training_step(self, batch) -> dict:
        """
        Full per-batch update sequence: α → critics → actor → targets.

        Called by Lightning's training loop once per mini-batch.
        Returns a dict of scalar losses for Lightning's logging system.

        Args:
            batch: Mini-batch sampled from ReplayDataset.

        Returns:
            Dict with keys: alpha_loss, critic_loss, actor_loss.
        """
        alpha = ...   # exp(log_alpha), detached
        alpha_loss  = self.update_alpha(...)
        critic_loss = self.update_critics(batch, alpha)
        actor_loss  = self.update_actor(batch, alpha)
        self.update_targets()
        return {'alpha_loss': alpha_loss, 'critic_loss': critic_loss, 'actor_loss': actor_loss}

    def evaluate(self, n_episodes: int) -> float:
        """
        Run n_episodes of greedy evaluation and return mean episodic return.

        Uses PolicyNetwork.infer() (deterministic mean action) rather than
        PolicyNetwork.sample_with_logprob() — no entropy, no sampling noise.

        Args:
            n_episodes: Number of evaluation episodes. Typical: 100.

        Returns:
            mean_return: Average cumulative reward across all eval episodes.
        """
        ...
