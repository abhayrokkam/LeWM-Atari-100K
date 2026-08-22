import torch

from atari.preprocess import normalize_obs

class ImaginationEnv:
    """Batched latent environment driven by a learned world model."""
    def __init__(
        self,
        max_horizon,
        world_model,
        history_size,
        dataset,
        burn_in_length=5,
        cached_fraction=0.7,
    ):
        """Initialize the imagination environment.

        Args:
            max_horizon: Maximum number of imagined steps before truncation.
            world_model: World model used to encode and predict transitions.
            history_size: Number of latent history steps retained.
            dataset: Replay-backed dataset used to sample initial contexts.
            burn_in_length: Number of observations used to initialize agent memory.
            cached_fraction: Fraction of contexts drawn from cached embeddings.
        """
        self.world_model = world_model
        self.dataset = dataset
        self.history_size = history_size
        self.burn_in_length = burn_in_length
        self.cached_fraction = cached_fraction

        self.max_horizon = max_horizon
        self.device = next(world_model.parameters()).device

        self.elapsed = None
        self.emb_history = None
        self.emb_act_history = None

    @torch.no_grad()
    def _sample_cached_context(self, count, burn_in_data):
        """Sample contiguous contexts from the latest world-model embeddings."""
        context_size = self.burn_in_length + 1
        embeddings = burn_in_data["embeddings"]
        actions = burn_in_data["actions"]
        batch_indices = torch.randint(
            embeddings.size(0),
            (count,),
            device=embeddings.device,
        )
        starts = torch.randint(
            embeddings.size(1) - context_size + 1,
            (count,),
            device=embeddings.device,
        )
        observation_indices = starts.unsqueeze(1) + torch.arange(
            context_size,
            device=embeddings.device,
        )
        action_indices = starts.unsqueeze(1) + torch.arange(
            context_size - 1,
            device=embeddings.device,
        )
        return (
            embeddings[batch_indices.unsqueeze(1), observation_indices],
            actions[batch_indices.unsqueeze(1), action_indices],
        )

    @torch.no_grad()
    def _sample_replay_context(self, count, burn_in_data):
        """Encode replay contexts with the encoder matching the cache."""
        context_size = self.burn_in_length + 1
        batch = self.dataset.sample_context(count, context_size)
        observations = normalize_obs(
            batch["obs"].to(self.device, non_blocking=True)
        )
        embeddings = self.world_model.encode(
            observations,
            encoder=burn_in_data["encoder"],
            projector=burn_in_data["projector"],
        )
        actions = batch["action"].to(self.device, non_blocking=True).long()
        return embeddings, actions[:, :-1]

    @torch.no_grad()
    def _sample_context(self, batch_size, burn_in_data):
        """Build cached/replay burn-in contexts for imagined environments."""
        cached_count = int(batch_size * self.cached_fraction)
        replay_count = batch_size - cached_count
        cached_embeddings, cached_actions = self._sample_cached_context(
            cached_count,
            burn_in_data,
        )
        replay_embeddings, replay_actions = self._sample_replay_context(
            replay_count,
            burn_in_data,
        )
        return (
            torch.cat((cached_embeddings, replay_embeddings), dim=0),
            torch.cat((cached_actions, replay_actions), dim=0),
        )

    @torch.no_grad()
    def reset(self, batch_size, burn_in_data):
        """Reset a batch of imagined trajectories from replay contexts.

        Args:
            batch_size: Number of imagined trajectories to initialize.
            burn_in_data: Cached embeddings, actions, and matching encoder copy.

        Returns:
            Full latent contexts used to initialize agent memory.
        """
        self.elapsed = torch.zeros(batch_size, device=self.device)
        context_embeddings, context_actions = self._sample_context(
            batch_size,
            burn_in_data,
        )
        context_action_embeddings = self.world_model.encode_action(context_actions)
        self.emb_history = context_embeddings[:, -self.history_size:]
        self.emb_act_history = context_action_embeddings[:, -self.history_size + 1:]
        return context_embeddings

    @torch.no_grad()
    def step(self, action):
        """Advance every imagined trajectory by one action.

        Args:
            action: Discrete action tensor for the trajectory batch.

        Returns:
            Next latent states, rewards, termination flags, truncation flags,
            and an information dictionary containing combined done flags.
        """
        act_emb = self.world_model.encode_action(action).unsqueeze(1)
        self.emb_act_history = torch.cat([self.emb_act_history, act_emb], dim=1)

        next_emb, reward_logits, done_logits = self.world_model.transition(self.emb_history, self.emb_act_history)
        next_emb = next_emb.squeeze(1)
        
        reward = self.world_model.decode_reward(reward_logits).squeeze(1)
        terminated = done_logits.squeeze(1).argmax(dim=-1).bool()
        
        self.elapsed += 1
        truncated = self.elapsed >= self.max_horizon
        
        done = terminated | truncated
        
        self.emb_history = torch.cat([self.emb_history, next_emb.unsqueeze(1)], dim=1)[:, -self.history_size:]
        self.emb_act_history = self.emb_act_history[:, -self.history_size + 1:]
        
        return next_emb, reward, terminated, truncated, {'done': done}
