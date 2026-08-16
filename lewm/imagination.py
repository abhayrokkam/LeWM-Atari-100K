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
            world_model: World model used to encode contexts and transitions.
            history_size: Number of prior latent/action pairs retained.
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
        self.emb = None
        self.context = None

    @torch.no_grad()
    def _sample_context(self, batch_size):
        """Sample and encode initial latent contexts.

        Args:
            batch_size: Number of independent contexts to sample.

        Returns:
            Current latent state and its preceding latent/action history.
        """
        batch = self.dataset.sample_context(batch_size, self.history_size + 1)
        obs = normalize_obs(batch['obs'].to(self.device, non_blocking=True))
        actions = batch['action'].to(self.device, non_blocking=True).long()
        
        emb = self.world_model.encode(obs)
        act_emb = self.world_model.encode_action(actions)
        return emb[:, -1:], emb[:, :-1], act_emb[:, :-1]

    @torch.no_grad()
    def reset(self, batch_size=None):
        """Reset a batch of imagined trajectories from replay contexts.

        Args:
            batch_size: Number of imagined trajectories to initialize.

        Returns:
            The current latent state and context for each trajectory.
        """
        self.elapsed = torch.zeros(batch_size, device=self.device)
        self.emb, self.emb_history, self.emb_act_history = self._sample_context(batch_size)
        self.context = self.world_model.compute_context(
            self.emb_history,
            self.emb_act_history,
        )[:, -1:]
        return self.emb.squeeze(1), self.context.squeeze(1)

    @torch.no_grad()
    def step(self, action):
        """Advance every imagined trajectory by one action.

        Args:
            action: Discrete action tensor for the trajectory batch.

        Returns:
            Next latent states and contexts, rewards, termination flags,
            truncation flags, and an information dictionary containing done flags.
        """
        act_emb = self.world_model.encode_action(action).unsqueeze(1)
        next_emb, reward_logits, done_logits = self.world_model.transition(
            self.emb,
            act_emb,
            self.context,
        )
        
        reward = self.world_model.decode_reward(reward_logits).squeeze(1)
        terminated = done_logits.squeeze(1).argmax(dim=-1).bool()
        
        self.elapsed += 1
        truncated = self.elapsed >= self.max_horizon
        
        done = terminated | truncated
        
        self.emb_history = torch.cat([self.emb_history, self.emb], dim=1)[:, -self.history_size:]
        self.emb_act_history = torch.cat(
            [self.emb_act_history, act_emb],
            dim=1,
        )[:, -self.history_size:]
        self.context = self.world_model.compute_context(
            self.emb_history,
            self.emb_act_history,
        )[:, -1:]
        self.emb = next_emb
        
        return (
            next_emb.squeeze(1),
            self.context.squeeze(1),
            reward,
            terminated,
            truncated,
            {'done': done},
        )
