"""Actor objective for joint tracking and visual control."""

from torch import Tensor


def visual_policy_loss(J: Tensor, auxiliary: Tensor, *, weight: float, tracker_share: float):
    """Combine imagined returns with alignment between the two encoders."""
    split = round(len(J) * tracker_share)
    # Latent supervision is summed outside discounted returns and GAE (SuperVisualMimic, Sec. 3.3, Eq. (7)).
    bc = auxiliary.sum()
    return -J.mean() + weight * bc, {
        "Loss/LatentBC": bc, "Imagine/tracker_return": J[:split].mean(), "Imagine/vision_return": J[split:].mean(),
    }
