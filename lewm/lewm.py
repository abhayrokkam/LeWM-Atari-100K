import copy

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from .modules import SIGReg

def detach_clone(v):
    """Detach and clone tensors while leaving other values unchanged."""
    return v.detach().clone() if torch.is_tensor(v) else v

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

class LeWM(nn.Module):
    """Latent world model for Atari observation sequences."""

    def __init__(
        self,
        encoder,
        context_model,
        action_encoder,
        transition_head,
        reward_head,
        done_head,
        projector=None,
        transition_projector=None,
        ema_momentum=0.998,
    ):
        """Initialize the encoders, context model, and transition heads.

        Args:
            encoder: Image encoder that produces latent frame embeddings.
            context_model: Causal Transformer that summarizes latent/action history.
            action_encoder: Encoder for discrete actions.
            transition_head: Module that predicts the next latent state.
            reward_head: Module that predicts reward-distribution logits.
            done_head: Module that predicts termination logits.
            projector: Optional projection applied to image embeddings.
            transition_projector: Optional projection applied to next-latent predictions.
            ema_momentum: Momentum used to update the target observation encoder.
        """
        super().__init__()

        self.encoder = encoder
        self.context_model = context_model
        self.action_encoder = action_encoder
        self.transition_head = transition_head
        self.reward_head = reward_head
        self.done_head = done_head
        self.projector = projector or nn.Identity()
        self.transition_projector = transition_projector or nn.Identity()

        self.target_encoder = copy.deepcopy(self.encoder)
        self.target_projector = copy.deepcopy(self.projector)
        self.target_encoder.requires_grad_(False)
        self.target_projector.requires_grad_(False)
        self.target_encoder.eval()
        self.target_projector.eval()

        self.register_buffer("ema_momentum", torch.tensor(ema_momentum))

        self.sigreg = SIGReg()

        reward_bins = torch.linspace(-15, 15, 255)
        self.register_buffer("reward_bins", reward_bins)
        self.register_buffer("reward_bins_linear", symexp(reward_bins))

    def train(self, mode=True):
        """Set training mode while keeping the EMA target branch in evaluation mode."""
        super().train(mode)
        self.target_encoder.eval()
        self.target_projector.eval()
        return self

    def encode(self, pixels):
        """Encode preprocessed Atari frames into latent sequences.

        Args:
            pixels: Frame tensor with batch, time, channel, height, and width axes.

        Returns:
            Encoded frame embeddings with batch and time axes restored.
        """
        b = pixels.size(0)
        flattened = rearrange(pixels, "b t c h w -> (b t) c h w")                       # (b, t, c, h, w) -> (bt, c, h, w)
        output = self.encoder(flattened, interpolate_pos_encoding=True)                 # (bt, c, h, w) -> (bt, tokens, z)
        emb = output.last_hidden_state[:, 0]                                            # (bt, tokens, d) -> (bt, z)
        emb = self.projector(emb)                                                       # (bt, z) -> (bt, z)
        return rearrange(emb, "(b t) d -> b t d", b=b)                                  # (bt, z) -> (b, t, z)

    @torch.no_grad()
    def encode_target(self, pixels):
        """Encode prediction targets with the EMA observation encoder."""
        b = pixels.size(0)
        flattened = rearrange(pixels, "b t c h w -> (b t) c h w")
        output = self.target_encoder(flattened, interpolate_pos_encoding=True)
        emb = output.last_hidden_state[:, 0]
        emb = self.target_projector(emb)
        return rearrange(emb, "(b t) d -> b t d", b=b)

    @torch.no_grad()
    def update_target_encoder(self):
        """Update the target observation encoder from the online encoder by EMA."""
        module_pairs = (
            (self.encoder, self.target_encoder),
            (self.projector, self.target_projector),
        )
        for online_module, target_module in module_pairs:
            for online_param, target_param in zip(
                online_module.parameters(),
                target_module.parameters(),
            ):
                target_param.mul_(self.ema_momentum).add_(
                    (1.0 - self.ema_momentum) * online_param.detach()
                )

            for online_buffer, target_buffer in zip(
                online_module.buffers(),
                target_module.buffers(),
            ):
                if target_buffer.is_floating_point():
                    target_buffer.mul_(self.ema_momentum).add_(
                        (1.0 - self.ema_momentum) * online_buffer
                    )
                else:
                    target_buffer.copy_(online_buffer)

    def encode_action(self, actions):
        """Encode integer Atari actions as embedding sequences."""
        return self.action_encoder(actions)                                             # (b, t) -> (b, t, z)

    def compute_context(self, emb, act_emb):
        """Compute context states from aligned historical latent/action pairs.

        Args:
            emb: Latent history ending at ``z_{t-1}``.
            act_emb: Action history ending at ``a_{t-1}``.

        Returns:
            Context states whose final element is ``h_t``. No current ``z_t`` is
            included in this computation.
        """
        return self.context_model(emb, act_emb)                                        # (b, t, z), (b, t, z) -> (b, t, z)

    def predict_next(self, emb, act_emb, context):
        """Predict ``z_{t+1}`` from ``z_t``, ``a_t``, and prior context ``h_t``."""
        if emb.shape != act_emb.shape or emb.shape != context.shape:
            raise ValueError("Latent, action, and context tensors must be aligned")
        transition = torch.cat([emb, act_emb, context], dim=-1)
        next_emb = self.transition_head(transition)                                    # (b, t, 3z) -> (b, t, z)
        next_emb = self.transition_projector(
            rearrange(next_emb, "b t d -> (b t) d")
        )
        return rearrange(next_emb, "(b t) d -> b t d", b=emb.size(0))

    def predict_reward(self, emb, act_emb, next_emb):
        """Predict reward-distribution logits for latent transitions.

        Args:
            emb: Current latent states.
            act_emb: Encoded actions for the transitions.
            next_emb: Next latent states.

        Returns:
            Reward-distribution logits for each transition.
        """
        transition = torch.cat([emb, act_emb, next_emb], dim=-1)
        return self.reward_head(transition)                                             # (b, t, 3z) -> (b, t, 255)

    def decode_reward(self, reward_logits):
        """Decode categorical reward logits into scalar rewards."""
        reward_probs = reward_logits.float().softmax(dim=-1)
        return (reward_probs * self.reward_bins_linear).sum(dim=-1)

    def predict_done(self, emb, act_emb, next_emb):
        """Predict termination logits for latent transitions.

        Args:
            emb: Current latent states.
            act_emb: Encoded actions for the transitions.
            next_emb: Next latent states.

        Returns:
            Binary termination logits for each transition.
        """
        transition = torch.cat([emb, act_emb, next_emb], dim=-1)
        return self.done_head(transition)                                               # (b, t, 3z) -> (b, t, 2)

    def transition(self, emb, act_emb, context):
        """Predict the next latent state, reward logits, and termination logits.

        Args:
            emb: Current latent state ``z_t``.
            act_emb: Current encoded action ``a_t``.
            context: Historical context ``h_t`` computed through timestep ``t - 1``.

        Returns:
            A tuple of next-state embeddings, reward logits, and termination logits.
        """
        nxt_emb = self.predict_next(emb, act_emb, context)
        
        current_emb = emb.detach()
        current_act_emb = act_emb.detach()

        next_emb = nxt_emb.detach()
        nxt_rew = self.predict_reward(
            current_emb,
            current_act_emb,
            next_emb,
        )                                                                               # (b, 1, 255)
        nxt_don = self.predict_done(current_emb, current_act_emb, next_emb)             # (b, 1, 2)
        
        return nxt_emb, nxt_rew, nxt_don
    
    def context_sequence(self, emb, act_emb, history_size: int = 3):
        """Compute per-timestep contexts using bounded historical windows.

        Args:
            emb: Historical latent pairs starting at ``z_0``.
            act_emb: Actions aligned with ``emb``.
            history_size: Maximum number of prior state/action pairs in a context.

        Returns:
            Full-window contexts ``h_history_size, ..., h_t``. Context ``h_i``
            ends at pair ``(z_{i-1}, a_{i-1})`` and never contains ``z_i``.
        """
        b, t, _ = emb.shape
        if t < history_size:
            raise ValueError("Sequence is shorter than history_size")

        num_windows = t - history_size + 1
        ctx_emb = torch.stack(
            [
                emb[:, step - history_size:step, :]
                for step in range(history_size, t + 1)
            ],
            dim=1,
        )
        ctx_act = torch.stack(
            [
                act_emb[:, step - history_size:step, :]
                for step in range(history_size, t + 1)
            ],
            dim=1,
        )

        ctx_emb = rearrange(ctx_emb, "b w h d -> (b w) h d")
        ctx_act = rearrange(ctx_act, "b w h d -> (b w) h d")
        window_contexts = self.compute_context(ctx_emb, ctx_act)
        window_contexts = rearrange(
            window_contexts,
            "(b w) h d -> b w h d",
            b=b,
            w=num_windows,
        )
        return window_contexts[:, :, -1, :]

    def loss(
            self,
            observations,
            actions,
            rewards,
            dones,
            loss_weights,
            history_size = 3,
    ):
        """
        Input: Preprocessed observations, actions,
                rewards, dones, loss_weights: dict
        Output: Dictionary containing all loss terms

        need to send rewards and dones as tensors of shape (b, t)
        """
        emb = self.encode(observations)
        target_emb = self.encode_target(observations)
        act_emb = self.encode_action(actions)
        context = self.context_sequence(
            emb[:, :-2, :],
            act_emb[:, :-2, :],
            history_size,
        )
        next_emb = self.predict_next(
            emb[:, history_size:-1, :],
            act_emb[:, history_size:-1, :],
            context,
        )

        transition_loss = (
            target_emb[:, history_size + 1:, :] - next_emb
        ).pow(2).mean()
        sigreg_loss = self.sigreg(emb.transpose(0, 1))

        pred_rew = self.predict_reward(
            emb[:, :-1, :],
            act_emb[:, :-1, :],
            emb[:, 1:, :],
        )
        reward_targets = two_hot(symlog(detach_clone(rewards[:, :-1])), self.reward_bins)

        pred_done = self.predict_done(
            emb[:, :-1, :],
            act_emb[:, :-1, :],
            emb[:, 1:, :],
        )
        done_targets = detach_clone(dones[:, :-1]).long()

        reward_log_probs = F.log_softmax(pred_rew.float(), dim=-1)
        rew_loss = -(reward_targets * reward_log_probs).sum(dim=-1).mean()
        don_loss = F.cross_entropy(pred_done.transpose(1, 2), done_targets)

        total_loss = (
            (loss_weights['transition_loss'] * transition_loss)
            + (loss_weights['sigreg_loss'] * sigreg_loss)
            + ((loss_weights['rew_loss'] * rew_loss))
            + (loss_weights['don_loss'] * don_loss)
        )

        losses = {
            'transition_loss': transition_loss,
            'sigreg_loss': sigreg_loss,
            'rew_loss': rew_loss,
            'don_loss': don_loss,
            'total_loss': total_loss
        }

        return losses
