import json
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class Replay:
    """Preallocated in-memory replay with an inspectable HDF5 snapshot."""

    def __init__(
        self,
        path,
        obs_shape=(3, 224, 224),
        capacity=100_000,
        device="cuda",
        mode="w",
        metadata=None,
    ):
        """Initialize replay tensors and their HDF5 backing file.

        Args:
            path: Path of the HDF5 replay snapshot.
            obs_shape: Shape of a single stored observation.
            capacity: Maximum number of transitions held in memory.
            device: Device on which to allocate replay tensors.
            mode: HDF5 file opening mode.
            metadata: Optional metadata persisted with the replay.
        """
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        self.obs_shape = tuple(int(dim) for dim in obs_shape)
        self.capacity = int(capacity)
        self.device = torch.device(device)
        self.metadata = metadata or {}

        self.obs = torch.empty(
            (self.capacity, *self.obs_shape),
            dtype=torch.uint8,
            device=self.device,
        )
        self.action = torch.empty(
            self.capacity,
            dtype=torch.uint8,
            device=self.device,
        )
        self.reward = torch.empty(
            self.capacity,
            dtype=torch.float32,
            device=self.device,
        )
        self.done = torch.empty(
            self.capacity,
            dtype=torch.bool,
            device=self.device,
        )
        self.episode_idx = torch.empty(
            self.capacity,
            dtype=torch.int32,
            device=self.device,
        )
        self.step_idx = torch.empty(
            self.capacity,
            dtype=torch.int32,
            device=self.device,
        )

        self.file = h5py.File(self.path, mode)
        self._init_datasets()

        self._total_steps = 0
        self._flushed_steps = 0
        self._episode_lengths = []
        self._episode_offsets = []
        self._episode_end_obs = []
        self._current_episode_idx = None
        self._need_new_episode = True
        self._last_next_obs = None

        if mode in {"a", "r"} and self.file["action"].shape[0] > 0:
            self._restore()

    def _init_datasets(self):
        """Create empty HDF5 datasets when the replay file is new."""
        if "obs" in self.file:
            if self.file["obs"].dtype != np.dtype("uint8"):
                raise ValueError("Existing replay observations must use uint8 storage")
            if "next_obs" not in self.file:
                raise ValueError(
                    "Existing replay is missing next_obs. Terminal observations cannot be reconstructed; create a new replay snapshot."
                )
            return

        maxshape = (None,)
        self.file.create_dataset(
            "obs",
            shape=(0, *self.obs_shape),
            maxshape=(None, *self.obs_shape),
            dtype="uint8",
            chunks=(min(32, self.capacity), *self.obs_shape),
        )
        self.file.create_dataset(
            "next_obs",
            shape=(0, *self.obs_shape),
            maxshape=(None, *self.obs_shape),
            dtype="uint8",
            chunks=(min(32, self.capacity), *self.obs_shape),
        )
        self.file.create_dataset(
            "action",
            shape=(0,),
            maxshape=maxshape,
            dtype="uint8",
            chunks=True,
        )
        self.file.create_dataset(
            "reward",
            shape=(0,),
            maxshape=maxshape,
            dtype="float32",
            chunks=True,
        )
        self.file.create_dataset(
            "done",
            shape=(0,),
            maxshape=maxshape,
            dtype="bool",
            chunks=True,
        )
        self.file.create_dataset(
            "episode_idx",
            shape=(0,),
            maxshape=maxshape,
            dtype="int32",
            chunks=True,
        )
        self.file.create_dataset(
            "step_idx",
            shape=(0,),
            maxshape=maxshape,
            dtype="int32",
            chunks=True,
        )
        self.file.create_dataset(
            "ep_len",
            shape=(0,),
            maxshape=maxshape,
            dtype="int32",
            chunks=True,
        )
        self.file.create_dataset(
            "ep_offset",
            shape=(0,),
            maxshape=maxshape,
            dtype="int64",
            chunks=True,
        )
        self.file.attrs["metadata_json"] = json.dumps(self.metadata, sort_keys=True)

    def _restore(self):
        """Restore in-memory replay state from the HDF5 datasets."""
        total_steps = int(self.file["action"].shape[0])
        if total_steps > self.capacity:
            raise ValueError("Existing replay is larger than the configured capacity")

        for name in ("obs", "action", "reward", "done", "episode_idx", "step_idx"):
            value = torch.from_numpy(np.asarray(self.file[name][:])).to(self.device)
            getattr(self, name)[:total_steps].copy_(value)

        self._total_steps = total_steps
        self._flushed_steps = total_steps
        self._episode_lengths = self.file["ep_len"][:].astype(np.int64).tolist()
        self._episode_offsets = self.file["ep_offset"][:].astype(np.int64).tolist()
        self._episode_end_obs = [None] * len(self._episode_lengths)
        self.metadata = json.loads(self.file.attrs.get("metadata_json", "{}"))

        self._last_next_obs = torch.from_numpy(
            np.asarray(self.file["next_obs"][total_steps - 1])
        ).to(self.device)
        for episode_idx, (offset, length) in enumerate(
            zip(self._episode_offsets, self._episode_lengths)
        ):
            final_step = offset + length - 1
            if length > 0 and bool(self.file["done"][final_step]):
                self._episode_end_obs[episode_idx] = torch.from_numpy(
                    np.asarray(self.file["next_obs"][final_step])
                ).to(self.device)

        if total_steps > 0 and not bool(self.done[total_steps - 1]):
            self._current_episode_idx = len(self._episode_lengths) - 1
            self._need_new_episode = False

    @property
    def size(self):
        """Return the number of transitions currently available in memory."""
        return min(self._total_steps, self.capacity)

    @property
    def total_steps(self):
        """Return the total number of transitions appended to the replay."""
        return self._total_steps

    @property
    def num_episodes(self):
        """Return the number of episodes recorded by the replay."""
        return len(self._episode_lengths)

    @property
    def episode_lengths(self):
        """Return the recorded lengths of all replay episodes."""
        return self._episode_lengths

    @property
    def episode_offsets(self):
        """Return the global starting step of each replay episode."""
        return self._episode_offsets

    def _start_new_episode(self):
        """Initialize bookkeeping for a newly appended episode."""
        self._episode_offsets.append(self._total_steps)
        self._episode_lengths.append(0)
        self._episode_end_obs.append(None)
        self._current_episode_idx = len(self._episode_lengths) - 1
        self._need_new_episode = False

    def append(self, obs, action, reward, done, next_obs):
        """Append one environment transition to the replay.

        Args:
            obs: Observation associated with the transition.
            action: Discrete action taken from the observation.
            reward: Reward received for the transition.
            done: Whether the transition ends its episode.
            next_obs: Observation reached by the transition, before any reset.

        Raises:
            ValueError: If the action cannot be stored as an unsigned byte.
        """
        if self._total_steps - self._flushed_steps >= self.capacity:
            self.flush()

        if self._need_new_episode:
            self._start_new_episode()

        action = int(action)
        if not 0 <= action <= 255:
            raise ValueError(f"Action {action} cannot be represented as uint8")

        idx = self._total_steps % self.capacity
        episode_idx = self._current_episode_idx
        step_idx = self._episode_lengths[episode_idx]

        self.obs[idx].copy_(torch.as_tensor(obs, dtype=torch.uint8, device=self.device))
        next_obs = torch.as_tensor(
            next_obs,
            dtype=torch.uint8,
            device=self.device,
        )
        self.action[idx] = action
        self.reward[idx] = float(reward)
        self.done[idx] = bool(done)
        self.episode_idx[idx] = episode_idx
        self.step_idx[idx] = step_idx

        self._episode_lengths[episode_idx] = step_idx + 1
        self._total_steps += 1
        self._last_next_obs = next_obs.clone()

        if done:
            self._episode_end_obs[episode_idx] = next_obs.clone()
            self._current_episode_idx = None
            self._need_new_episode = True

    def get_recent_observations(self, count):
        """Return recent observations from the unfinished episode only."""
        if self._need_new_episode:
            return self.obs[:0]

        episode_length = self._episode_lengths[self._current_episode_idx]
        available = min(count, episode_length, self.capacity)
        indices = torch.arange(
            self._total_steps - available,
            self._total_steps,
            device=self.device,
        ) % self.capacity
        return self.obs.index_select(0, indices)

    def next_observation(self, steps):
        """Return the true post-transition observation for global steps.

        Non-terminal transitions share storage with the next replay row. Episode
        endpoints are kept separately so terminal observations are never
        replaced by the following reset observation.
        """
        steps = torch.as_tensor(steps, dtype=torch.long, device=self.device)
        original_shape = steps.shape
        flat_steps = steps.reshape(-1)
        oldest_step = max(0, self._total_steps - self.capacity)
        if (
            torch.any(flat_steps < oldest_step)
            or torch.any(flat_steps >= self._total_steps)
        ):
            raise IndexError("Requested transition is not available in replay")

        next_indices = (flat_steps + 1) % self.capacity
        result = self.obs.index_select(0, next_indices).clone()

        latest_mask = flat_steps == self._total_steps - 1
        if torch.any(latest_mask):
            if self._last_next_obs is None:
                raise RuntimeError("Latest transition has no next observation")
            result[latest_mask] = self._last_next_obs

        replay_indices = flat_steps % self.capacity
        done_mask = self.done.index_select(0, replay_indices)
        if torch.any(done_mask):
            episode_indices = self.episode_idx.index_select(0, replay_indices)
            for position in torch.nonzero(done_mask, as_tuple=False).flatten().tolist():
                episode_idx = int(episode_indices[position])
                endpoint = self._episode_end_obs[episode_idx]
                if endpoint is None:
                    raise RuntimeError(
                        f"Episode {episode_idx} has no terminal observation"
                    )
                result[position] = endpoint

        return result.reshape(*original_shape, *self.obs_shape)

    def flush(self):
        """Persist all transitions and episode metadata not yet on disk."""
        if self._flushed_steps == self._total_steps:
            return

        start = self._flushed_steps
        end = self._total_steps
        indices = torch.arange(start, end, device=self.device) % self.capacity

        for name in ("obs", "action", "reward", "done", "episode_idx", "step_idx"):
            dataset = self.file[name]
            dataset.resize((end, *dataset.shape[1:]))
            value = getattr(self, name).index_select(0, indices).cpu().numpy()
            dataset[start:end] = value

        next_obs = self.next_observation(
            torch.arange(start, end, device=self.device)
        ).cpu().numpy()
        self.file["next_obs"].resize((end, *self.obs_shape))
        self.file["next_obs"][start:end] = next_obs

        self._flushed_steps = end

        num_episodes = self.num_episodes
        self.file["ep_len"].resize((num_episodes,))
        self.file["ep_offset"].resize((num_episodes,))
        self.file["ep_len"][:] = np.asarray(self._episode_lengths, dtype=np.int32)
        self.file["ep_offset"][:] = np.asarray(self._episode_offsets, dtype=np.int64)
        self.file.flush()

    def close(self):
        """Flush pending transitions and close the HDF5 replay file."""
        if self.file:
            self.flush()
            self.file.close()

    def __enter__(self):
        """Return this replay from a context manager."""
        return self

    def __exit__(self, exc_type, exc, tb):
        """Close the replay when leaving a context manager."""
        self.close()


class ReplaySequenceDataset(Dataset):
    """Sample fixed-length sequences directly from an in-memory replay."""

    def __init__(
        self,
        replay,
        seq_len: int,
        batch_size: int,
        num_batches: int,
        allow_cross_episode: bool = False,
        keys: Sequence[str] = ("obs", "action", "reward", "done"),
    ):
        """Initialize fixed-length sampling over a replay.

        Args:
            replay: In-memory replay from which sequences are sampled.
            seq_len: Number of consecutive transitions per sequence. Full
                training samples contain one additional endpoint observation.
            batch_size: Default number of sequences per training batch.
            num_batches: Number of sampled batches exposed by the dataset.
            allow_cross_episode: Whether sampled sequences may span episodes.
            keys: Replay tensor names included in sampled batches.
        """
        self.replay = replay
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.num_batches = int(num_batches)
        self.keys = tuple(keys)
        self.allow_cross_episode = allow_cross_episode

        self.num_steps = 0
        self.num_episodes = 0
        self.oldest_step = 0
        self.metadata = {}
        self.episode_lengths = np.array([], dtype=np.int64)
        self.episode_offsets = np.array([], dtype=np.int64)
        self.episode_groups = ()
        self.episode_group_weights = np.array([], dtype=np.float64)
        self.chosen_starts = np.array([], dtype=np.int64)

        self.refresh()

    def refresh(self):
        """Refresh replay metadata and resample dataset start positions.

        Returns:
            The number of sampled sequence starts now available.
        """
        self.num_steps = self.replay.total_steps
        self.num_episodes = self.replay.num_episodes
        self.oldest_step = max(0, self.num_steps - self.replay.capacity)
        self.metadata = self.replay.metadata
        self.episode_lengths = np.asarray(
            self.replay.episode_lengths,
            dtype=np.int64,
        )
        self.episode_offsets = np.asarray(
            self.replay.episode_offsets,
            dtype=np.int64,
        )
        self.episode_groups, self.episode_group_weights = self._build_episode_groups()
        self.resample()
        return len(self.chosen_starts)

    def resample(self):
        """Resample the sequence starts exposed through dataset indexing."""
        self.chosen_starts = self._sample_starts(
            self.batch_size * self.num_batches
        )
        return len(self.chosen_starts)

    def _build_episode_groups(self):
        """Build weighted groups of episodes eligible for sequence sampling.

        Returns:
            A tuple containing valid episode groups and normalized group weights.
        """
        if self.allow_cross_episode:
            return (), np.array([], dtype=np.float64)

        episode_groups = np.array_split(np.arange(self.num_episodes), 4)
        group_weights = (0.1, 0.2, 0.2, 0.5)
        valid_groups = []
        valid_group_weights = []

        episode_ends = self.episode_offsets + self.episode_lengths
        available_offsets = np.maximum(self.episode_offsets, self.oldest_step)
        available_lengths = np.maximum(episode_ends - available_offsets, 0)

        for episode_group, group_weight in zip(episode_groups, group_weights):
            episode_group = episode_group[
                available_lengths[episode_group] >= self.seq_len
            ]
            if len(episode_group) > 0:
                valid_groups.append(episode_group)
                valid_group_weights.append(group_weight)

        valid_group_weights = np.asarray(valid_group_weights, dtype=np.float64)
        if len(valid_group_weights) > 0:
            valid_group_weights /= valid_group_weights.sum()

        return tuple(valid_groups), valid_group_weights

    def _sample_starts(self, count):
        """Sample valid global sequence start positions.

        Args:
            count: Number of sequence starts to sample.

        Returns:
            An array of sampled global step indices.
        """
        if self.allow_cross_episode:
            num_valid_starts = self.num_steps - self.oldest_step - self.seq_len + 1
            if num_valid_starts <= 0:
                return np.array([], dtype=np.int64)
            return np.random.randint(
                self.oldest_step,
                self.oldest_step + num_valid_starts,
                size=count,
                dtype=np.int64,
            )

        if len(self.episode_groups) == 0:
            return np.array([], dtype=np.int64)

        sampled_groups = np.random.choice(
            len(self.episode_groups),
            size=count,
            p=self.episode_group_weights,
        )
        starts = np.empty(count, dtype=np.int64)
        episode_ends = self.episode_offsets + self.episode_lengths
        available_offsets = np.maximum(self.episode_offsets, self.oldest_step)

        for group_idx, episode_group in enumerate(self.episode_groups):
            sample_idx = np.flatnonzero(sampled_groups == group_idx)
            if len(sample_idx) == 0:
                continue

            episode_idx = np.random.choice(episode_group, size=len(sample_idx))
            num_episode_starts = (
                episode_ends[episode_idx]
                - available_offsets[episode_idx]
                - self.seq_len
                + 1
            )
            relative_starts = (
                np.random.random(len(sample_idx)) * num_episode_starts
            ).astype(np.int64)
            starts[sample_idx] = available_offsets[episode_idx] + relative_starts

        return starts

    def _get_batch(self, starts, seq_len, include_next_obs=False):
        """Gather replay sequences from global start positions.

        Args:
            starts: Global step indices at which sequences begin.
            seq_len: Number of consecutive transitions per sequence.
            include_next_obs: Append the final transition's next observation to
                the observation sequence.

        Returns:
            A mapping from configured replay keys to batched tensors.

        Raises:
            RuntimeError: If no complete sequence is available.
        """
        if len(starts) == 0:
            raise RuntimeError("Replay does not contain a complete sequence yet")
        if include_next_obs and self.allow_cross_episode:
            raise ValueError(
                "T+1 observation batches cannot cross episode boundaries"
            )

        starts = torch.as_tensor(starts, dtype=torch.long, device=self.replay.device)
        offsets = torch.arange(seq_len, device=self.replay.device)
        indices = (starts.unsqueeze(1) + offsets) % self.replay.capacity
        batch = {
            key: getattr(self.replay, key)[indices]
            for key in self.keys
        }
        if include_next_obs and "obs" in batch:
            endpoint_steps = starts + seq_len - 1
            endpoint_obs = self.replay.next_observation(endpoint_steps)
            batch["obs"] = torch.cat(
                (batch["obs"], endpoint_obs.unsqueeze(1)),
                dim=1,
            )
        return batch

    def __len__(self):
        """Return the number of sampled sequences in the dataset."""
        return len(self.chosen_starts)

    def __getitem__(self, idx):
        """Return one sampled replay sequence by dataset index."""
        batch = self._get_batch(
            np.asarray([self.chosen_starts[idx]], dtype=np.int64),
            self.seq_len,
            include_next_obs=True,
        )
        return {key: value[0] for key, value in batch.items()}

    def sample_batch(self, count):
        """Sample a fresh batch of full-length replay sequences."""
        return self._get_batch(
            self._sample_starts(count),
            self.seq_len,
            include_next_obs=True,
        )

    def sample_context(self, count, history_size):
        """Sample random history windows from replay sequences.

        Args:
            count: Number of history windows to sample.
            history_size: Number of transitions in each history window.

        Returns:
            A mapping from configured replay keys to context tensors.

        Raises:
            ValueError: If the history is longer than the dataset sequence.
        """
        if history_size > self.seq_len:
            raise ValueError("history_size cannot exceed the replay sequence length")

        starts = self._sample_starts(count)
        offsets = torch.randint(
            self.seq_len - history_size + 1,
            (count,),
        ).numpy()
        return self._get_batch(starts + offsets, history_size)

    def close(self):
        """Release dataset resources; the dataset currently owns none."""
        pass
