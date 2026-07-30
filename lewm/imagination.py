import torch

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
        batch = self.dataset.sample_batch(batch_size)
        obs = batch['obs']
        actions = batch['action']

        batch_idx = torch.arange(batch_size).unsqueeze(1)
        start = torch.randint(
            obs.shape[1] - self.history_size + 1,
            (batch_size, 1),
        )
        time_idx = start + torch.arange(self.history_size).unsqueeze(0)

        obs = obs[batch_idx, time_idx].to(self.device).float()
        actions = actions[batch_idx, time_idx].to(self.device).long()
        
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
        
        reward = torch.distributions.Categorical(logits=reward_logits.squeeze(1)).sample().float() - 1
        terminated = torch.distributions.Categorical(logits=done_logits.squeeze(1)).sample().bool()
        
        self.elapsed += 1
        truncated = self.elapsed >= self.max_horizon
        
        done = terminated | truncated
        
        self.emb_history = torch.cat([self.emb_history, next_emb.unsqueeze(1)], dim=1)[:, -self.history_size:]
        self.emb_act_history = self.emb_act_history[:, -self.history_size + 1:]
        
        return next_emb, reward, terminated, truncated, {'done': done}
