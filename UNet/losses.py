from pytorch_msssim import ssim
import torch.nn as nn

class L1SSIMLoss(nn.Module):
    def __init__(self, alpha=0.8):
        super().__init__()
        self.alpha = alpha
        self.l1 = nn.L1Loss()

    def forward(self, pred, target):
        l1_loss = self.l1(pred, target)
        ssim_loss = 1 - ssim(pred, target, data_range=1.0, size_average=True)
        total = self.alpha * l1_loss + (1 - self.alpha) * ssim_loss
        return total, l1_loss.item(), ssim_loss.item()