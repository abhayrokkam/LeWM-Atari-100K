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
        predictor,
        action_encoder,
        reward_head,
        done_head,
        projector=None,
        pred_proj=None,
    ):
        """Initialize world-model encoders, predictors, and transition heads.

        Args:
            encoder: Image encoder that produces latent frame embeddings.
            predictor: Autoregressive latent-state predictor.
            action_encoder: Encoder for discrete actions.
            reward_head: Module that predicts reward-distribution logits.
            done_head: Module that predicts termination logits.
            projector: Optional projection applied to image embeddings.
            pred_proj: Optional projection applied to predicted embeddings.
        """
        super().__init__()

        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.reward_head = reward_head
        self.done_head = done_head
        self.projector = projector or nn.Identity()
        self.pred_proj = pred_proj or nn.Identity()

        self.sigreg = SIGReg()

        reward_bins = torch.linspace(-15, 15, 255)
        self.register_buffer("reward_bins", reward_bins)
        self.register_buffer("reward_bins_linear", symexp(reward_bins))

    def encode(self, pixels, encoder=None, projector=None):
        """Encode preprocessed Atari frames into latent sequences.

        Args:
            pixels: Frame tensor with batch, time, channel, height, and width axes.
            encoder: Optional encoder snapshot used instead of the online encoder.
            projector: Optional matching projector snapshot.

        Returns:
            Encoded frame embeddings with batch and time axes restored.
        """
        b = pixels.size(0)
        encoder = self.encoder if encoder is None else encoder
        projector = self.projector if projector is None else projector
        flattened = rearrange(pixels, "b t c h w -> (b t) c h w")                       # (b, t, c, h, w) -> (bt, c, h, w)
        output = encoder(flattened, interpolate_pos_encoding=True)                      # (bt, c, h, w) -> (bt, tokens, z)
        emb = output.last_hidden_state[:, 0]                                            # (bt, tokens, d) -> (bt, z)
        emb = projector(emb)                                                           # (bt, z) -> (bt, z)
        return rearrange(emb, "(b t) d -> b t d", b=b)                                  # (bt, z) -> (b, t, z)

    def encode_action(self, actions):
        """Encode integer Atari actions as embedding sequences."""
        return self.action_encoder(actions)                                             # (b, t) -> (b, t, z)

    def predict(self, emb, act_emb):
        """Predict latent embeddings from state and action histories.

        Args:
            emb: Latent state history.
            act_emb: Action embeddings aligned with the latent history.

        Returns:
            Predicted latent embeddings.
        """
        preds = self.predictor(emb, act_emb)                                            # (b, t, z), (b, t, z) -> (b, t, z)
        preds = self.pred_proj(rearrange(preds, "b t d -> (b t) d"))                    # (b, t, z) -> (bt, z) -> (bt, z)
        return rearrange(preds, "(b t) d -> b t d", b=emb.size(0))                      # (bt, z) -> (b, t, z)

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

    def transition(self, emb, act_emb):
        """Predict the next latent state, reward logits, and termination logits.

        Args:
            emb: Latent-state history.
            act_emb: Encoded action history aligned with ``emb``.

        Returns:
            A tuple of next-state embeddings, reward logits, and termination logits.
        """
        nxt_emb = self.predict(emb, act_emb)[:, -1, :].unsqueeze(1)                     # (b, t, z), (b, t, z) -> (b, z) -> (b, 1, z)
        
        current_emb = emb[:, -1:, :].detach()
        current_act_emb = act_emb[:, -1:, :].detach()

        next_emb = nxt_emb.detach()
        nxt_rew = self.predict_reward(
            current_emb,
            current_act_emb,
            next_emb,
        )                                                                               # (b, 1, 255)
        nxt_don = self.predict_done(current_emb, current_act_emb, next_emb)             # (b, 1, 2)
        
        return nxt_emb, nxt_rew, nxt_don
    
    def predicted_sequence(
        self,
        emb,
        act_emb,
        history_size: int = 3,
        random_switch_probability: float = 0.0,
    ):
        """Predict latent states using bounded autoregressive histories.

        Args:
            emb: Sequence of latent state embeddings.
            act_emb: Sequence of aligned action embeddings.
            history_size: Maximum number of prior steps used for prediction.
            random_switch_probability: Probability of using a predicted latent
                instead of its encoded counterpart in the next history window.

        Returns:
            Predicted latent sequence.
        """
        b, t, _ = emb.shape
        pred_emb = []

        prefix_steps = min(history_size - 1, t)
        for step in range(1, prefix_steps + 1):
            ctx_emb = emb[:, :step, :]
            ctx_act = act_emb[:, :step, :]

            nxt_emb = self.predict(ctx_emb, ctx_act)[:, -1:, :]
            pred_emb.append(nxt_emb)

        if t >= history_size and random_switch_probability == 0.0:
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
            window_preds = self.predictor(ctx_emb, ctx_act)
            window_preds = rearrange(
                window_preds,
                "(b w) h d -> b w h d",
                b=b,
                w=num_windows,
            )

            window_emb = []
            for window_idx in range(num_windows):
                projected = self.pred_proj(
                    rearrange(window_preds[:, window_idx], "b h d -> (b h) d")
                )
                projected = rearrange(
                    projected,
                    "(b h) d -> b h d",
                    b=b,
                    h=history_size,
                )
                window_emb.append(projected[:, -1:, :])

            nxt_emb = torch.cat(window_emb, dim=1)
            pred_emb.append(nxt_emb)

        elif t >= history_size:
            ctx_emb = emb[:, :history_size, :]

            for step in range(history_size, t + 1):
                ctx_act = act_emb[:, step - history_size:step, :]
                nxt_emb = self.predict(ctx_emb, ctx_act)[:, -1:, :]
                pred_emb.append(nxt_emb)

                if step < t:
                    encoded_emb = emb[:, step:step + 1, :]
                    if random_switch_probability == 1.0:
                        conditioning_emb = nxt_emb
                    else:
                        use_prediction = torch.rand(
                            b, 1, 1, device=emb.device
                        ) < random_switch_probability
                        conditioning_emb = torch.where(
                            use_prediction, nxt_emb, encoded_emb
                        )
                    ctx_emb = torch.cat(
                        [ctx_emb[:, 1:, :], conditioning_emb], dim=1
                    )

        return torch.cat(pred_emb, dim=1)

    def loss(
            self,
            observations,
            actions,
            rewards,
            dones,
            loss_weights,
            history_size = 3,
            random_switch_probability = 0.0,
            return_embeddings = False,
    ):
        """Compute all world-model training losses.

        Args:
            observations: Batch of preprocessed observation sequences (t+1).
            actions: Batch of discrete action sequences (t).
            rewards: Reward tensor with batch and time dimensions (t).
            dones: Termination tensor with batch and time dimensions (t).
            loss_weights: Mapping of loss names to scalar weights.
            history_size: Maximum latent history used for prediction.
            random_switch_probability: Probability of conditioning future
                predictions on predicted rather than encoded latents.
            return_embeddings: Whether to also return detached encoded observations.

        Returns:
            A dictionary containing each loss term, optionally paired with the
            detached encoded observations.
        """
        emb = self.encode(observations)
        act_emb = self.encode_action(actions)

        pred_emb = self.predicted_sequence(
            emb[:, :-1, :],
            act_emb,
            history_size,
            random_switch_probability,
        )

        target_emb = emb[:, 1:, :].detach()
        pred_loss = (
            target_emb - pred_emb
        ).pow(2).mean()

        sigreg_loss = self.sigreg(emb.transpose(0, 1))

        pred_rew = self.predict_reward(
            emb[:, :-1, :],
            act_emb,
            emb[:, 1:, :],
        )
        reward_targets = two_hot(symlog(detach_clone(rewards)), self.reward_bins)

        pred_done = self.predict_done(
            emb[:, :-1, :],
            act_emb,
            emb[:, 1:, :],
        )
        done_targets = detach_clone(dones).long()

        reward_log_probs = F.log_softmax(pred_rew.float(), dim=-1)
        rew_loss = -(reward_targets * reward_log_probs).sum(dim=-1).mean()
        don_loss = F.cross_entropy(pred_done.transpose(1, 2), done_targets)

        total_loss = (
            (loss_weights['pred_loss'] * pred_loss) 
            + (loss_weights['sigreg_loss'] * sigreg_loss) 
            + ((loss_weights['rew_loss'] * rew_loss)) 
            + (loss_weights['don_loss'] * don_loss)
        )
        
        losses = {
            'pred_loss': pred_loss,
            'sigreg_loss': sigreg_loss,
            'rew_loss': rew_loss,
            'don_loss': don_loss,
            'total_loss': total_loss
        }

        if return_embeddings:
            return losses, emb.detach()
        return losses
