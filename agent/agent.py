import copy

import torch
import torch.nn as nn
from torch.distributions import Categorical
import torch.nn.functional as F

def symlog(x):
    """Apply the signed logarithm transform to a tensor."""
    return x.sign() * torch.log1p(x.abs())

def symexp(x):
    """Apply the inverse signed logarithm transform to a tensor."""
    return x.sign() * torch.expm1(x.abs())

def two_hot(x, bins):
    """Encode values by linearly interpolating between adjacent bins.

    Args:
        x: Values to encode.
        bins: Ordered bin centers spanning the supported value range.

    Returns:
        A tensor containing a two-hot distribution for each input value.
    """
    x = x.clamp(bins[0], bins[-1])
    position = (x - bins[0]) / (bins[-1] - bins[0]) * (bins.numel() - 1)
    lower = position.floor().long()
    upper = position.ceil().long()
    upper_weight = position - lower
    lower_weight = 1 - upper_weight

    return (
        F.one_hot(lower, bins.numel()) * lower_weight.unsqueeze(-1)
        + F.one_hot(upper, bins.numel()) * upper_weight.unsqueeze(-1)
    )

class ReturnNorm(nn.Module):
    """Percentile-based return normalization."""

    def __init__(self, decay=0.99, device=None):
        """Initialize running return quantiles.

        Args:
            decay: Exponential decay applied to the running quantiles.
            device: Device on which to allocate the normalization buffers.
        """
        super().__init__()
        self.register_buffer("quantiles", torch.tensor([0.05, 0.95], device=device))
        self.register_buffer("decay", torch.tensor(decay, device=device))
        self.register_buffer("low", torch.zeros(1, device=device))
        self.register_buffer("high", torch.zeros(1, device=device))
        self.register_buffer("scale", torch.ones(1, device=device))

    @torch.no_grad()
    def update(self, returns):
        """Update the running return range from a batch of returns."""
        returns = returns.float()
        return_low, return_high = torch.quantile(
            returns.flatten(),
            self.quantiles,
        )
        self.low.copy_(self.decay * self.low + (1 - self.decay) * return_low)
        self.high.copy_(self.decay * self.high + (1 - self.decay) * return_high)
        self.scale.copy_(torch.maximum(
            torch.ones_like(self.scale),
            self.high - self.low,
        ))

    def forward(self, returns):
        """Normalize returns using the running percentile range."""
        return (returns - self.low) / self.scale

@torch.no_grad()
def compute_lambda_returns(
    rew,
    end,
    trunc,
    val_bootstrap,
    gamma,
    lambda_,
):
    """Compute temporally bootstrapped lambda returns.

    Args:
        rew: Reward tensor with batch and time dimensions.
        end: Tensor indicating true episode terminations.
        trunc: Tensor indicating truncated episodes.
        val_bootstrap: Value estimates used for temporal bootstrapping.
        gamma: Reward discount factor.
        lambda_: Lambda-return mixing factor.

    Returns:
        The lambda return for every batch and time position.
    """
    assert rew.ndim == 2 and rew.size() == end.size() == trunc.size() == val_bootstrap.size()

    end = end.float()
    trunc = trunc.float()

    end_or_trunc = (end + trunc).clip(max=1)
    not_end = 1 - end
    not_trunc = 1 - trunc

    lambda_returns = rew + not_end * gamma * (not_trunc * (1 - lambda_) + trunc) * val_bootstrap

    if lambda_ == 0:
        return lambda_returns

    last = val_bootstrap[:, -1]
    for t in reversed(range(rew.size(1))):
        lambda_returns[:, t] += end_or_trunc[:, t].logical_not() * gamma * lambda_ * last
        last = lambda_returns[:, t]

    return lambda_returns

class ActorCritic(nn.Module):
    """Feed-forward actor-critic conditioned on latent state and history context."""

    def __init__(
        self,
        input_dim,
        context_dim,
        hidden_dim,
        num_actions,
    ):
        """Initialize the actor and critic networks.

        Args:
            input_dim: Size of each input latent state.
            context_dim: Size of each Transformer context state.
            hidden_dim: Width of the actor and critic hidden layers.
            num_actions: Number of discrete actions produced by the actor.
        """
        super().__init__()

        self.hidden_dim = hidden_dim
        self.register_buffer("value_bins", torch.linspace(-20, 20, 255))

        self.actor_adapter = nn.Sequential(
            nn.Linear(input_dim + context_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.critic_adapter = nn.Sequential(
            nn.Linear(input_dim + context_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        self.critic_linear = nn.Linear(hidden_dim, self.value_bins.numel())
        self.actor_linear = nn.Linear(hidden_dim, num_actions)

        self.actor_linear.weight.data.fill_(0)
        self.actor_linear.bias.data.fill_(0)
        self.critic_linear.weight.data.fill_(0)
        self.critic_linear.bias.data.fill_(0)

    @property
    def device(self) -> torch.device:
        """Return the device containing the actor-critic parameters."""
        return self.actor_linear.weight.device

    def decode_value(self, val_logit):
        """Decode categorical value logits into scalar values."""
        val_logit = val_logit.float()
        return (val_logit.softmax(dim=-1) * symexp(self.value_bins)).sum(dim=-1)

    def predict_act_value(self, obs, context):
        """Predict action and value logits from latent observations and context.

        Args:
            obs: Latent observations with one, two, or three dimensions.
            context: Historical context with the same leading dimensions as ``obs``.

        Returns:
            A tuple of action logits, value logits, and input features.
        """
        assert obs.ndim in (1, 2, 3)
        if obs.shape[:-1] != context.shape[:-1]:
            raise ValueError("Latent observations and contexts must be aligned")

        obs = obs.to(self.device)
        context = context.to(self.device)

        features = torch.cat([obs, context], dim=-1)
        act_logit = self.actor_linear(self.actor_adapter(features))
        val_logit = self.critic_linear(self.critic_adapter(features))

        return act_logit, val_logit, features

class Agent(nn.Module):
    """Train and evaluate an actor-critic policy in imagined environments."""

    def __init__(
        self,
        input_dim,
        context_dim,
        hidden_dim,
        num_envs,
        num_actions,
        rollout_steps,
        device,
    ):
        """Initialize the policy, target critic, and return normalizer.

        Args:
            input_dim: Size of each latent observation.
            context_dim: Size of each Transformer context state.
            hidden_dim: Width of the actor and critic hidden layers.
            num_envs: Number of parallel imagined environments.
            num_actions: Number of discrete actions available to the policy.
            rollout_steps: Number of steps in each imagined rollout.
            device: Device on which to run the agent.
        """
        super().__init__()
        self.input_dim = input_dim
        self.context_dim = context_dim
        self.hidden_dim = hidden_dim
        self.num_envs = num_envs
        self.rollout_steps = rollout_steps

        self.device = torch.device(device)
        self.model = ActorCritic(
            self.input_dim,
            self.context_dim,
            self.hidden_dim,
            num_actions,
        ).to(self.device)
        self.critic_target = nn.Sequential(
            copy.deepcopy(self.model.critic_adapter),
            copy.deepcopy(self.model.critic_linear),
        ).requires_grad_(False).eval()
        self.return_norm = ReturnNorm(device=self.device)

    @torch.no_grad()
    def update_critic_target(self, decay):
        """Update target-critic parameters with exponential averaging.

        Args:
            decay: Fraction of the previous target parameters to retain.
        """
        if decay == 1:
            return

        source_modules = (
            self.model.critic_adapter,
            self.model.critic_linear,
        )

        for source_module, target_module in zip(
            source_modules,
            self.critic_target,
        ):
            for source_parameter, target_parameter in zip(
                source_module.parameters(),
                target_module.parameters(),
            ):
                if decay == 0:
                    target_parameter.data.copy_(source_parameter.data)
                else:
                    difference = target_parameter - source_parameter
                    difference.mul_(1.0 - decay)
                    target_parameter.sub_(difference)
    @torch.no_grad()
    def act(self, obs, context, deterministic, temperature=1.0):
        """Select an action from latent observations and historical context.

        Args:
            obs: A single latent observation.
            context: Historical context aligned with ``obs``.
            deterministic: Whether to select the highest-logit action.
            temperature: Sampling temperature used for stochastic actions.

        Returns:
            The selected action as a Python integer.
        """
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
            context = context.unsqueeze(0)
        
        act_logit, _, _ = self.model.predict_act_value(obs, context)
        if deterministic:
            action = torch.argmax(act_logit, dim=-1)
        else:
            action = Categorical(logits=act_logit.float() / temperature).sample()
        
        return int(action.item())

    @torch.no_grad()
    def imagine(self, imagination_env):
        """Collect one rollout from an imagination environment.

        The imagination environment does not reset internally after
        termination/truncation. Therefore, a mask is created so that
        the loss ignores all steps after the first dead step.

        Args:
            imagination_env: Batched world-model environment to roll out.

        Returns:
            A dictionary containing rollout tensors for policy optimization.
        """
        with torch.no_grad():
            obs, context = imagination_env.reset(self.num_envs)

        obs = obs.to(self.device)
        context = context.to(self.device)

        all_obs = []
        all_contexts = []
        all_actions = []
        all_rewards = []
        all_truncated = []
        all_terminated = []
        all_target_val_logits = []
        all_val_bootstraps = []
        all_masks = []

        self.critic_target.eval()
        alive = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

        for step in range(self.rollout_steps):
            act_logit, val_logit, features = self.model.predict_act_value(obs, context)
            val = self.model.decode_value(val_logit)
            target_val_logit = self.critic_target(features)

            if step > 0:
                all_val_bootstraps[-1] = val.detach().clone()

            action = Categorical(logits=act_logit.float()).sample()

            next_obs, next_context, rew, terminated, truncated, info = imagination_env.step(action)

            next_obs = next_obs.to(self.device)
            next_context = next_context.to(self.device)
            rew = rew.to(self.device)
            terminated = terminated.to(self.device).bool()
            truncated = truncated.to(self.device).bool()

            mask = alive.float()
            dead = torch.logical_or(terminated, truncated)
            alive = torch.logical_and(alive, torch.logical_not(dead))

            all_obs.append(obs)
            all_contexts.append(context)
            all_actions.append(action)
            all_rewards.append(rew)
            all_truncated.append(truncated)
            all_terminated.append(terminated)
            all_target_val_logits.append(target_val_logit)
            all_val_bootstraps.append(None)
            all_masks.append(mask)
            obs = next_obs
            context = next_context

        _, val_bootstrap_logit, _ = self.model.predict_act_value(obs, context)
        val_bootstrap = self.model.decode_value(val_bootstrap_logit)

        all_val_bootstraps[-1] = val_bootstrap.detach().clone()

        return {
            "obs": torch.stack(all_obs, dim=1),
            "context": torch.stack(all_contexts, dim=1),
            "actions": torch.stack(all_actions, dim=1),
            "rewards": torch.stack(all_rewards, dim=1),
            "truncated": torch.stack(all_truncated, dim=1),
            "terminated": torch.stack(all_terminated, dim=1),
            "target_val_logits": torch.stack(all_target_val_logits, dim=1),
            "val_bootstraps": torch.stack(all_val_bootstraps, dim=1),
            "mask": torch.stack(all_masks, dim=1),
        }

    def loss(
        self,
        rollout,
        cfg,
    ):
        """Compute actor and critic losses for an imagined rollout.

        Args:
            rollout: Mapping of tensors produced by :meth:`imagine`.
            cfg: Agent-training configuration containing loss coefficients.

        Returns:
            A tuple containing actor loss, critic loss, and detached metrics.
        """
        gamma = cfg.gamma
        lambda_ = cfg.lambda_

        actions = rollout["actions"]
        rewards = rollout["rewards"]
        truncated = rollout["truncated"]
        terminated = rollout["terminated"]
        act_logits, val_logits, _ = self.model.predict_act_value(
            rollout["obs"],
            rollout["context"],
        )
        act_logits = act_logits.float()
        val_logits = val_logits.float()
        vals = self.model.decode_value(val_logits)
        target_vals = self.model.decode_value(rollout["target_val_logits"].float())
        val_bootstraps = rollout["val_bootstraps"].float()
        mask = rollout["mask"].float()

        dist = Categorical(logits=act_logits)

        lambda_returns = compute_lambda_returns(
            rewards,
            terminated,
            truncated,
            val_bootstraps,
            gamma,
            lambda_,
        )

        self.return_norm.update(lambda_returns)
        advantage = self.return_norm(lambda_returns) - self.return_norm(vals)

        valid_count = mask.sum().clamp_min(1.0)
        imagination_reward_mean = (rewards * mask).sum() / valid_count

        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()

        loss_actions = (-(log_prob * advantage.detach()) * mask).sum() / valid_count

        value_targets = two_hot(symlog(lambda_returns.detach()), self.model.value_bins)
        value_cross_entropy = -(value_targets * F.log_softmax(val_logits, dim=-1)).sum(dim=-1)
        critic_targets = two_hot(symlog(target_vals.detach()), self.model.value_bins)
        target_cross_entropy = -(critic_targets * F.log_softmax(val_logits, dim=-1)).sum(dim=-1)
        value_cross_entropy = value_cross_entropy + target_cross_entropy
        loss_values = (value_cross_entropy * mask).sum() / valid_count
        loss_values = cfg.weight_value_loss * loss_values

        entropy = (entropy * mask).sum() / valid_count
        loss_entropy = -cfg.weight_entropy_loss * entropy

        loss_actor = loss_actions + loss_entropy
        loss_critic = loss_values
        loss_total = loss_actor + loss_critic

        metrics = {
            "loss_total": loss_total.detach(),
            "loss_actions": loss_actions.detach(),
            "loss_values": loss_values.detach(),
            "loss_entropy": loss_entropy.detach(),
            "policy_entropy": entropy.detach(),
            "mean_imagine_rew": imagination_reward_mean.detach(),
            "valid_steps": valid_count.detach(),
        }

        return loss_actor, loss_critic, metrics
