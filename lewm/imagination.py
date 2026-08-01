import torch

from atari.preprocess import normalize_obs

class ImaginationEnv:
    """
    Batched Env
    """
    def __init__(
        self,
        max_horizon,
        world_model,
        history_size,
        dataset,
    ):
        self.world_model = world_model
        self.dataset = dataset
        self.history_size = history_size

        self.max_horizon = max_horizon
        self.device = next(world_model.parameters()).device

        self.elapsed = None
        self.emb_history = None
        self.emb_act_history = None

    @torch.no_grad()
    def _sample_context(self, batch_size):
        batch = self.dataset.sample_context(batch_size, self.history_size)
        obs = normalize_obs(batch['obs'].to(self.device, non_blocking=True))
        actions = batch['action'].to(self.device, non_blocking=True).long()
        
        emb = self.world_model.encode(obs)
        act_emb = self.world_model.encode_action(actions)
        return emb, act_emb[:, :-1]

    @torch.no_grad()
    def reset(self, batch_size=None):
        self.elapsed = torch.zeros(batch_size, device=self.device)
        self.emb_history, self.emb_act_history = self._sample_context(batch_size)
        return self.emb_history

    @torch.no_grad()
    def step(self, action):
        act_emb = self.world_model.encode_action(action).unsqueeze(1)
        self.emb_act_history = torch.cat([self.emb_act_history, act_emb], dim=1)

        next_emb, reward_logits, done_logits = self.world_model.transition(self.emb_history, self.emb_act_history)
        next_emb = next_emb.squeeze(1)
        
        reward = torch.distributions.Categorical(logits=reward_logits.squeeze(1).float()).sample().float() - 1
        terminated = torch.distributions.Categorical(logits=done_logits.squeeze(1).float()).sample().bool()
        
        self.elapsed += 1
        truncated = self.elapsed >= self.max_horizon
        
        done = terminated | truncated
        
        self.emb_history = torch.cat([self.emb_history, next_emb.unsqueeze(1)], dim=1)[:, -self.history_size:]
        self.emb_act_history = self.emb_act_history[:, -self.history_size + 1:]
        
        return next_emb, reward, terminated, truncated, {'done': done}
