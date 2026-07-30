import json
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

class Replay:
    """Simple inspectable one-game HDF5 replay store.

    Transition-level datasets:
        obs:         (N, H, W, C)
        action:      (N,)
        reward:      (N,)
        done:        (N,)
        episode_idx: (N,)
        step_idx:    (N,)

    Episode-level datasets:
        ep_len:      (num_episodes,)
        ep_offset:   (num_episodes,)
    
    mode='w' so that each time you run the train, the file is re-written, if 'a', its only append
    """

    def __init__(
        self,
        path,
        obs_shape=(3, 224, 224),
        mode="w",
        metadata=None,
    ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        self.obs_shape = tuple(obs_shape)
        self.file = h5py.File(self.path, mode)

        if mode != "r":
            self._init_datasets(metadata)
            self._restore_episode_state()

    def _init_datasets(self, metadata=None):
        if "obs" in self.file:
            return

        metadata = metadata or {}
        maxshape = (None,)

        self.file.create_dataset(
            "obs",
            shape=(0, *self.obs_shape),
            maxshape=(None, *self.obs_shape),
            dtype="float32",
            chunks=(1, *self.obs_shape),
        )

        self.file.create_dataset(
            "action",
            shape=(0,),
            maxshape=maxshape,
            dtype="int64",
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
            dtype="int64",
            chunks=True,
        )

        self.file.create_dataset(
            "episode_idx",
            shape=(0,),
            maxshape=maxshape,
            dtype="int64",
            chunks=True,
        )

        self.file.create_dataset(
            "step_idx",
            shape=(0,),
            maxshape=maxshape,
            dtype="int64",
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

        self.file.attrs["metadata_json"] = json.dumps(metadata, sort_keys=True)

    def _restore_episode_state(self):
        """Restore episode tracking when opening an existing replay file in append mode."""

        if self.size == 0:
            self._current_episode_idx = None
            self._need_new_episode = True
            return

        if self.num_episodes == 0:
            raise RuntimeError(
                "Replay file has transitions but no episode metadata. "
                "The file may be corrupted or from an older replay format."
            )

        last_done = bool(self.file["done"][-1])

        if last_done:
            self._current_episode_idx = None
            self._need_new_episode = True
        else:
            self._current_episode_idx = self.num_episodes - 1
            self._need_new_episode = False

    @property
    def size(self):
        return int(self.file["action"].shape[0])

    @property
    def num_episodes(self):
        return int(self.file["ep_len"].shape[0])

    def _start_new_episode(self, offset):
        episode_idx = self.num_episodes

        self.file["ep_len"].resize((episode_idx + 1,))
        self.file["ep_offset"].resize((episode_idx + 1,))

        self.file["ep_len"][episode_idx] = 0
        self.file["ep_offset"][episode_idx] = int(offset)

        self._current_episode_idx = episode_idx
        self._need_new_episode = False

    def append(
        self,
        obs,
        action,
        reward,
        done,
    ):
        idx = self.size

        if self._need_new_episode:
            self._start_new_episode(offset=idx)

        episode_idx = self._current_episode_idx
        step_idx = int(self.file["ep_len"][episode_idx])

        for name in (
            "obs",
            "action",
            "reward",
            "done",
            "episode_idx",
            "step_idx",
        ):
            self.file[name].resize((idx + 1, *self.file[name].shape[1:]))

        self.file["obs"][idx] = np.asarray(obs, dtype=np.float32)
        self.file["action"][idx] = int(action)
        self.file["reward"][idx] = float(reward)
        self.file["done"][idx] = int(done)

        self.file["episode_idx"][idx] = int(episode_idx)
        self.file["step_idx"][idx] = int(step_idx)

        self.file["ep_len"][episode_idx] = step_idx + 1

        if done:
            self._current_episode_idx = None
            self._need_new_episode = True

    def flush(self):
        self.file.flush()

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

class ReplaySequenceDataset(Dataset):
    """Read-only Dataset that returns fixed-length replay sequences.

    Each item contains, by default:

        obs:    [T, C, H, W]
        action: [T]
        reward: [T]
        done:   [T]

    The replay file may also contain:
        episode_idx: [T]
        step_idx:    [T]

    If allow_cross_episode=False (default), ep_offset and ep_len are 
        used to avoid sequences that cross episode boundaries.

    This dataset supports refresh() so it can be reused while the underlying
    HDF5 replay file grows between training phases. Sequence starts are sampled
    hierarchically by episode group, episode, and step instead of materializing
    every valid start and its probability.

    Important:
        - Call refresh() only when no DataLoader workers are actively reading.
        - The replay writer should call flush() before refresh().
    """

    def __init__(
        self,
        path,
        seq_len: int,
        batch_size: int,
        num_batches: int,
        allow_cross_episode: bool = False,
        keys: Sequence[str] = ("obs", "action", "reward", "done"),
    ):
        self.path = Path(path)
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.num_batches = int(num_batches)
        self.keys = tuple(keys)
        self.allow_cross_episode = allow_cross_episode

        self._file = None

        self.num_steps = 0
        self.num_episodes = 0
        self.metadata = {}
        self.episode_lengths = np.array([], dtype=np.int64)
        self.episode_offsets = np.array([], dtype=np.int64)
        self.episode_groups = ()
        self.episode_group_weights = np.array([], dtype=np.float64)
        self.chosen_starts = np.array([], dtype=np.int64)

        self.refresh()

    def refresh(self):
        """Refresh dataset metadata and resample sequence starts.

        This should be called after the replay writer has appended new data and
        flushed the HDF5 file.

        This method closes any currently open read handle, reopens the file
        briefly, reloads the replay length and episode metadata, rebuilds the
        episode groups, and samples self.chosen_starts.
        """
        self.close()

        with h5py.File(self.path, "r") as f:
            self.num_steps = int(f["action"].shape[0])
            self.num_episodes = int(f["ep_len"].shape[0])

            metadata_json = f.attrs.get("metadata_json", "{}")
            self.metadata = json.loads(metadata_json)

            self.episode_lengths = np.asarray(f["ep_len"][:], dtype=np.int64)
            self.episode_offsets = np.asarray(f["ep_offset"][:], dtype=np.int64)

        self.episode_groups, self.episode_group_weights = self._build_episode_groups()
        self.resample()

        return len(self.chosen_starts)

    def resample(self):
        """Sample a new set of starts from the currently loaded metadata."""
        self.chosen_starts = self._sample_starts(
            self.batch_size * self.num_batches
        )
        return len(self.chosen_starts)

    def _build_episode_groups(self):
        if self.allow_cross_episode:
            return (), np.array([], dtype=np.float64)

        episode_groups = np.array_split(np.arange(self.num_episodes), 4)
        group_weights = (0.1, 0.1, 0.1, 0.7)
        valid_groups = []
        valid_group_weights = []

        for episode_group, group_weight in zip(episode_groups, group_weights):
            episode_group = episode_group[
                self.episode_lengths[episode_group] >= self.seq_len
            ]
            if len(episode_group) > 0:
                valid_groups.append(episode_group)
                valid_group_weights.append(group_weight)

        valid_group_weights = np.asarray(valid_group_weights, dtype=np.float64)
        if len(valid_group_weights) > 0:
            valid_group_weights /= valid_group_weights.sum()

        return tuple(valid_groups), valid_group_weights

    def _sample_starts(self, count):
        if self.allow_cross_episode:
            num_valid_starts = self.num_steps - self.seq_len + 1
            if num_valid_starts <= 0:
                return np.array([], dtype=np.int64)
            return np.random.randint(0, num_valid_starts, size=count, dtype=np.int64)

        if len(self.episode_groups) == 0:
            return np.array([], dtype=np.int64)

        sampled_groups = np.random.choice(
            len(self.episode_groups),
            size=count,
            p=self.episode_group_weights,
        )
        starts = np.empty(count, dtype=np.int64)

        for group_idx, episode_group in enumerate(self.episode_groups):
            sample_idx = np.flatnonzero(sampled_groups == group_idx)
            if len(sample_idx) == 0:
                continue

            episode_idx = np.random.choice(episode_group, size=len(sample_idx))
            num_episode_starts = self.episode_lengths[episode_idx] - self.seq_len + 1
            relative_starts = (
                np.random.random(len(sample_idx)) * num_episode_starts
            ).astype(np.int64)
            starts[sample_idx] = self.episode_offsets[episode_idx] + relative_starts

        return starts

    def _ensure_open(self):
        if self._file is None:
            self._file = h5py.File(self.path, "r")
        return self._file

    def __len__(self):
        return len(self.chosen_starts)

    def _get_start(self, start):
        end = start + self.seq_len

        f = self._ensure_open()
        sample = {}

        for key in self.keys:
            value = f[key][start:end]

            if key == "obs":
                tensor = torch.from_numpy(np.asarray(value)).float()

            elif key in {"action", "done", "episode_idx", "step_idx"}:
                tensor = torch.from_numpy(np.asarray(value)).long()

            elif key == "reward":
                tensor = torch.from_numpy(np.asarray(value)).float()

            else:
                tensor = torch.from_numpy(np.asarray(value))

            sample[key] = tensor

        return sample

    def __getitem__(self, idx):
        return self._get_start(int(self.chosen_starts[idx]))

    def sample_batch(self, count):
        starts = self._sample_starts(count)
        samples = [self._get_start(int(start)) for start in starts]
        return {
            key: torch.stack([sample[key] for sample in samples])
            for key in self.keys
        }

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file"] = None
        return state

    def __del__(self):
        self.close()
