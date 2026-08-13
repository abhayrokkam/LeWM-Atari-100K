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
    """SGF actor-critic with independent recurrent actor and critic paths."""

    def __init__(
        self,
        input_dim,
        hidden_dim,
        num_actions,
    ):
        """Initialize independent actor and critic recurrent networks.

        Args:
            input_dim: Size of each input latent state.
            hidden_dim: Width of the actor and critic hidden layers.
            num_actions: Number of discrete actions produced by the actor.
        """
        super().__init__()

        self.hidden_dim = hidden_dim
        self.register_buffer("value_bins", torch.linspace(-20, 20, 255))

        self.actor_adapter = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.critic_adapter = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.actor_lstm = nn.LSTMCell(hidden_dim, hidden_dim)
        self.critic_lstm = nn.LSTMCell(hidden_dim, hidden_dim)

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

    def initial_state(self, batch_size):
        """Return independent zero states for actor and critic trajectories."""
        actor_state = (
            torch.zeros(batch_size, self.hidden_dim, device=self.device),
            torch.zeros(batch_size, self.hidden_dim, device=self.device),
        )
        critic_state = (
            torch.zeros(batch_size, self.hidden_dim, device=self.device),
            torch.zeros(batch_size, self.hidden_dim, device=self.device),
        )
        return actor_state, critic_state

    def reset_state(self, state, reset):
        """Reset selected actor and critic trajectory states."""
        keep = torch.logical_not(reset.to(self.device).bool()).unsqueeze(-1)
        return tuple(
            tuple(value * keep for value in recurrent_state)
            for recurrent_state in state
        )

    def predict_act_value(self, obs, state=None):
        """Predict logits while advancing independent recurrent states.

        Args:
            obs: Latent observations with one, two, or three dimensions.
            state: Optional actor and critic ``(hx, cx)`` states.

        Returns:
            Action logits, value logits, and updated actor/critic states.
        """
        assert obs.ndim in (1, 2, 3)

        obs = obs.to(self.device)
        input_ndim = obs.ndim
        if input_ndim == 1:
            obs = obs.unsqueeze(0).unsqueeze(0)
        elif input_ndim == 2:
            obs = obs.unsqueeze(1)

        if state is None:
            state = self.initial_state(obs.size(0))

        actor_features = self.actor_adapter(obs)
        critic_features = self.critic_adapter(obs)
        actor_hx, actor_cx = state[0]
        critic_hx, critic_cx = state[1]
        actor_outputs = []
        critic_outputs = []

        for step in range(obs.size(1)):
            actor_hx, actor_cx = self.actor_lstm(
                actor_features[:, step],
                (actor_hx, actor_cx),
            )
            critic_hx, critic_cx = self.critic_lstm(
                critic_features[:, step],
                (critic_hx, critic_cx),
            )
            actor_outputs.append(actor_hx)
            critic_outputs.append(critic_hx)

        act_logit = self.actor_linear(torch.stack(actor_outputs, dim=1))
        val_logit = self.critic_linear(torch.stack(critic_outputs, dim=1))

        if input_ndim == 1:
            act_logit = act_logit[0, 0]
            val_logit = val_logit[0, 0]
        elif input_ndim == 2:
            act_logit = act_logit[:, 0]
            val_logit = val_logit[:, 0]

        state = (
            (actor_hx, actor_cx),
            (critic_hx, critic_cx),
        )
        return act_logit, val_logit, state

    @torch.no_grad()
    def burn_in(self, obs, state=None):
        """Reconstruct actor and critic state without retaining gradients."""
        if obs.size(-2) == 0:
            return self.initial_state(obs.size(0)) if state is None else state
        _, _, state = self.predict_act_value(obs, state)
        return state

class Agent(nn.Module):
    """Train and evaluate an actor-critic policy in imagined environments."""

    def __init__(
        self,
        input_dim,
        hidden_dim,
        num_envs,
        num_actions,
        rollout_steps,
        device,
        burn_in_length=5,
    ):
        """Initialize the policy, target critic, and return normalizer.

        Args:
            input_dim: Size of each latent observation.
            hidden_dim: Width of the actor and critic hidden layers.
            num_envs: Number of parallel imagined environments.
            num_actions: Number of discrete actions available to the policy.
            rollout_steps: Number of steps in each imagined rollout.
            device: Device on which to run the agent.
            burn_in_length: Number of replay observations used for burn-in.
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_envs = num_envs
        self.rollout_steps = rollout_steps
        self.burn_in_length = burn_in_length

        self.device = torch.device(device)
        self.model = ActorCritic(
            self.input_dim,
            self.hidden_dim,
            num_actions,
        ).to(self.device)
        self.critic_target = nn.ModuleList((
            copy.deepcopy(self.model.critic_adapter),
            copy.deepcopy(self.model.critic_lstm),
            copy.deepcopy(self.model.critic_linear),
        )).requires_grad_(False).eval()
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
            self.model.critic_lstm,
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
    def act(self, obs, state, deterministic, temperature=1.0):
        """Select an action from latent observations.

        Args:
            obs: A single latent observation.
            state: Current actor and critic recurrent states.
            deterministic: Whether to select the highest-logit action.
            temperature: Sampling temperature used for stochastic actions.

        Returns:
            The selected action and updated recurrent states.
        """
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
        
        act_logit, _, state = self.model.predict_act_value(obs, state)
        if deterministic:
            action = torch.argmax(act_logit, dim=-1)
        else:
            action = Categorical(logits=act_logit.float() / temperature).sample()
        
        return int(action.item()), state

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
            context = imagination_env.reset(
                self.num_envs,
                context_size=self.burn_in_length + 1,
            )

        context = context.to(self.device)
        obs = context[:, -1]
        burn_in_obs = context[:, :-1]
        online_initial_state = self.model.burn_in(burn_in_obs)
        online_state = online_initial_state

        self.critic_target.eval()
        target_features = self.critic_target[0](burn_in_obs)
        target_hx = torch.zeros_like(online_initial_state[1][0])
        target_cx = torch.zeros_like(online_initial_state[1][1])
        for step in range(target_features.size(1)):
            target_hx, target_cx = self.critic_target[1](
                target_features[:, step],
                (target_hx, target_cx),
            )

        all_obs = []
        all_actions = []
        all_rewards = []
        all_truncated = []
        all_terminated = []
        all_target_val_logits = []
        all_val_bootstraps = []
        all_masks = []

        alive = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

        for step in range(self.rollout_steps):
            act_logit, val_logit, online_state = self.model.predict_act_value(
                obs,
                online_state,
            )
            val = self.model.decode_value(val_logit)
            target_features = self.critic_target[0](obs)
            target_hx, target_cx = self.critic_target[1](
                target_features,
                (target_hx, target_cx),
            )
            target_val_logit = self.critic_target[2](target_hx)

            if step > 0:
                all_val_bootstraps[-1] = val.detach().clone()

            action = Categorical(logits=act_logit.float()).sample()

            next_obs, rew, terminated, truncated, info = imagination_env.step(action)

            next_obs = next_obs.to(self.device)
            rew = rew.to(self.device)
            terminated = terminated.to(self.device).bool()
            truncated = truncated.to(self.device).bool()

            mask = alive.float()
            dead = torch.logical_or(terminated, truncated)
            alive = torch.logical_and(alive, torch.logical_not(dead))

            all_obs.append(obs)
            all_actions.append(action)
            all_rewards.append(rew)
            all_truncated.append(truncated)
            all_terminated.append(terminated)
            all_target_val_logits.append(target_val_logit)
            all_val_bootstraps.append(None)
            all_masks.append(mask)
            obs = next_obs

        _, val_bootstrap_logit, online_state = self.model.predict_act_value(
            obs,
            online_state,
        )
        val_bootstrap = self.model.decode_value(val_bootstrap_logit)

        all_val_bootstraps[-1] = val_bootstrap.detach().clone()

        return {
            "initial_state": tuple(
                tuple(value.detach().clone() for value in recurrent_state)
                for recurrent_state in online_initial_state
            ),
            "obs": torch.stack(all_obs, dim=1),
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
            rollout["initial_state"],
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
