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
    ):
        """Initialize the imagination environment.

        Args:
            max_horizon: Maximum number of imagined steps before truncation.
            world_model: World model used to encode and predict transitions.
            history_size: Number of latent history steps retained.
            dataset: Replay-backed dataset used to sample initial contexts.
        """
        self.world_model = world_model
        self.dataset = dataset
        self.history_size = history_size

        self.max_horizon = max_horizon
        self.device = next(world_model.parameters()).device

        self.elapsed = None
        self.emb_history = None
        self.emb_act_history = None

    @torch.no_grad()
    def _sample_context(self, batch_size, context_size):
        """Sample and encode initial latent contexts.

        Args:
            batch_size: Number of independent contexts to sample.
            context_size: Number of replay observations to encode.

        Returns:
            A tuple of state embeddings and preceding action embeddings.
        """
        batch = self.dataset.sample_context(batch_size, context_size)
        obs = normalize_obs(batch['obs'].to(self.device, non_blocking=True))
        actions = batch['action'].to(self.device, non_blocking=True).long()
        
        emb = self.world_model.encode(obs)
        act_emb = self.world_model.encode_action(actions)
        return emb, act_emb

    @torch.no_grad()
    def reset(self, batch_size=None, context_size=None):
        """Reset a batch of imagined trajectories from replay contexts.

        Args:
            batch_size: Number of imagined trajectories to initialize.
            context_size: Number of replay observations returned for burn-in.

        Returns:
            The sampled latent-state histories.
        """
        context_size = context_size or self.history_size
        if context_size < self.history_size:
            raise ValueError("context_size cannot be smaller than history_size")

        self.elapsed = torch.zeros(batch_size, device=self.device)
        context_emb, context_act_emb = self._sample_context(
            batch_size,
            context_size,
        )
        self.emb_history = context_emb[:, -self.history_size:]
        self.emb_act_history = context_act_emb[:, -self.history_size:-1]
        return context_emb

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
