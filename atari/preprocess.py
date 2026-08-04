import numpy as np
import torch
from stable_pretraining import data as dt


def _to_chw(obs):
    """Convert an image observation from HWC layout to a uint8 CHW tensor."""
    arr = np.asarray(obs)
    arr = arr.transpose(2, 0 ,1)
    return torch.as_tensor(arr, dtype=torch.uint8)

def normalize_obs(obs):
    """Normalize image observations with ImageNet channel statistics."""
    obs = obs.float().mul_(1.0 / 255.0)
    mean = obs.new_tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    std = obs.new_tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
    return obs.sub(mean).div_(std)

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
