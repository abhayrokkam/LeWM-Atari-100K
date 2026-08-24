import numpy as np
import torch
from torch import nn
from stable_pretraining import data as dt

def _to_chw(obs):
    """Convert an image observation from HWC layout to a uint8 CHW tensor."""
    arr = np.asarray(obs)
    arr = arr.transpose(2, 0 ,1)
    return torch.as_tensor(arr, dtype=torch.uint8)

class RandomIntensity(nn.Module):
    """Apply image-wise multiplicative intensity jitter."""

    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        noise = torch.randn((x.shape[0], 1, 1, 1), device=x.device)
        noise = noise.clamp(-2.0, 2.0)
        return x * (1.0 + (self.scale * noise))

class RandomShift(nn.Module):
    """Apply replicate-padded random image shift."""

    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    @torch.no_grad()
    def forward(self, x):
        shift = self.shift
        n, _, h, w = x.shape
        x = nn.functional.pad(
            x,
            (shift, shift, shift, shift),
            mode='replicate',
        )
        w1 = np.random.randint(0, shift + 1, n)
        h1 = np.random.randint(0, shift + 1, n)
        out = []
        for i in range(n):
            w11 = w1[i]
            h11 = h1[i]
            out.append(x[i, :, h11:h11 + h, w11:w11 + w])
        return torch.stack(out, 0)

def normalize_scaled_obs(obs):
    """Normalize float image observations with ImageNet channel statistics."""
    mean = obs.new_tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    std = obs.new_tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
    return obs.sub(mean).div_(std)

def normalize_obs(obs):
    """Scale uint8 images and normalize them with ImageNet statistics."""
    obs = obs.float().mul_(1.0 / 255.0)
    return normalize_scaled_obs(obs)

def get_img_preprocessor(source: str, target: str, img_size: int = 224):
    """Build an image resize preprocessor.

    Args:
        source: Source field containing image observations.
        target: Target field for resized image observations.
        img_size: Output height and width in pixels.

    Returns:
        A composed image preprocessing transform.
    """
    resize = dt.transforms.Resize(img_size, source=source, target=target)
    return dt.transforms.Compose(resize)
