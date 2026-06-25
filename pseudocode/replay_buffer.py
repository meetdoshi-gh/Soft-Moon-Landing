"""
replay_buffer.py — Experience Replay Buffer & Mini-Batch Dataset
Soft Actor-Critic implementation skeleton

Abstraction level: structural skeleton — conveys design intent,
not executable logic. Internal data handling is intentionally omitted.
"""

from collections import deque


class ReplayBuffer:
    """
    Fixed-capacity circular buffer for storing environment interaction tuples.

    Stores transitions (observation, action, reward, next_observation, terminal_flag)
    collected during environment interaction. When capacity is reached, oldest
    transitions are discarded automatically (deque semantics).

    Design rationale: random uniform sampling from a large buffer breaks temporal
    correlation between consecutive transitions, stabilising gradient estimates
    for both actor and critic updates.
    """

    def __init__(self, capacity: int):
        """
        Args:
            capacity: Maximum number of transitions to retain.
                      Sized to provide sufficient experience diversity for stable learning.
        """
        self._storage = deque(maxlen=capacity)

    def store(self, transition: tuple) -> None:
        """
        Append a single (s, a, r, s', done) transition to the buffer.

        Args:
            transition: Tuple of (state, action, reward, next_state, done_flag).
        """
        ...

    def sample_batch(self, batch_size: int) -> list:
        """
        Draw a uniformly random mini-batch from the buffer without replacement.

        Args:
            batch_size: Number of transitions per mini-batch.

        Returns:
            List of batch_size transitions, randomly selected.
        """
        ...

    def __len__(self) -> int:
        """Return current number of stored transitions."""
        ...


class ReplayDataset:
    """
    Iterable dataset wrapper around ReplayBuffer for integration with the
    PyTorch Lightning training loop.

    Wraps the buffer in an IterableDataset interface so Lightning's
    train_dataloader can yield mini-batches through its standard data pipeline.
    Each call to __iter__ yields one mini-batch worth of experience tuples.

    Design rationale: decouples buffer sampling logic from the training module,
    making the mini-batch size independently configurable without modifying
    the buffer or the Lightning module.
    """

    def __init__(self, replay_buffer: ReplayBuffer, batch_size: int):
        """
        Args:
            replay_buffer: The replay buffer instance to sample from.
            batch_size:    Number of transitions per training step.
        """
        ...

    def __iter__(self):
        """
        Yield individual transitions from a single sampled mini-batch.

        Called by DataLoader at the start of each training step.
        """
        ...
