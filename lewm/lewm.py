import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from .modules import SIGReg

def detach_clone(v):
    return v.detach().clone() if torch.is_tensor(v) else v

def symlog(x):
    return x.sign() * torch.log1p(x.abs())

def symexp(x):
    return x.sign() * torch.expm1(x.abs())

def two_hot(x, bins):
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
    """
    """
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

    def encode(self, pixels):
        """
        Input: Preprocessed Atari frames
        Output: Encoded frames
        """
        b = pixels.size(0)
        flattened = rearrange(pixels, "b t c h w -> (b t) c h w")                       # (b, t, c, h, w) -> (bt, c, h, w)
        output = self.encoder(flattened, interpolate_pos_encoding=True)                 # (bt, c, h, w) -> (bt, tokens, z)
        emb = output.last_hidden_state[:, 0]                                            # (bt, tokens, d) -> (bt, z)
        emb = self.projector(emb)                                                       # (bt, z) -> (bt, z)
        return rearrange(emb, "(b t) d -> b t d", b=b)                                  # (bt, z) -> (b, t, z)

    def encode_action(self, actions):
        """
        Input: Atari actions (int)
        Output: Encoded action embeddings
        """
        return self.action_encoder(actions)                                             # (b, t) -> (b, t, z)

    def predict(self, emb, act_emb):
        """
        Input: Pixel embeddings, Action embeddings (should match history size)
        Output: Predicted embeddings
        """
        preds = self.predictor(emb, act_emb)                                            # (b, t, z), (b, t, z) -> (b, t, z)
        preds = self.pred_proj(rearrange(preds, "b t d -> (b t) d"))                    # (b, t, z) -> (bt, z) -> (bt, z)
        return rearrange(preds, "(b t) d -> b t d", b=emb.size(0))                      # (bt, z) -> (b, t, z)

    def predict_reward(self, emb, act_emb, next_emb):
        """
        Input: Current latent, encoded action, next latent
        Output: Predicted reward distribution logits
        """
        transition = torch.cat([emb, act_emb, next_emb], dim=-1)
        return self.reward_head(transition)                                             # (b, t, 3z) -> (b, t, 255)

    def decode_reward(self, reward_logits):
        reward_probs = reward_logits.float().softmax(dim=-1)
        return (reward_probs * self.reward_bins_linear).sum(dim=-1)

    def predict_done(self, emb, act_emb, next_emb):
        """
        Input: Current latent, encoded action, next latent
        Output: Predicted termination class logits
        """
        transition = torch.cat([emb, act_emb, next_emb], dim=-1)
        return self.done_head(transition)                                               # (b, t, 3z) -> (b, t, 2)

    ##################
    ## Interactions ##
    ##################

    def transition(self, emb, act_emb):
        """
        Input: Latent, Encoded action (in accordance with history_size)
        Output: Predicted latent, reward, done flag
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
    
    def predicted_sequence(self, emb, act_emb, history_size: int = 3):
        """
        Input: List of latents, actions embeddings
        Output: Predicted latents
        """
        b, t, _ = emb.shape
        pred_emb = []

        prefix_steps = min(history_size - 1, t)
        for step in range(1, prefix_steps + 1):
            ctx_emb = emb[:, :step, :]
            ctx_act = act_emb[:, :step, :]

            nxt_emb = self.predict(ctx_emb, ctx_act)[:, -1:, :]
            pred_emb.append(nxt_emb)

        if t >= history_size:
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

        return torch.cat(pred_emb, dim=1)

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
        act_emb = self.encode_action(actions)
        pred_emb = self.predicted_sequence(emb, act_emb, history_size)

        emb_detached = emb.detach()
        act_emb_detached = act_emb.detach()

        pred_loss = (
            emb[:, 1:, :] - pred_emb[:, :-1, :]
        ).pow(2).mean()
        sigreg_loss = self.sigreg(emb.transpose(0, 1))

        pred_rew = self.predict_reward(
            emb_detached[:, :-1, :],
            act_emb_detached[:, :-1, :],
            emb_detached[:, 1:, :],
        )
        reward_targets = two_hot(symlog(detach_clone(rewards[:, :-1])), self.reward_bins)

        pred_done = self.predict_done(
            emb_detached[:, :-1, :],
            act_emb_detached[:, :-1, :],
            emb_detached[:, 1:, :],
        )
        done_targets = detach_clone(dones[:, :-1]).long()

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

        return losses
