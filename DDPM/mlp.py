import torch
import torch.nn as nn
import math
# ── Sinusoidal time embedding ──────────────────────────────────────────────────
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        if not isinstance(t, torch.Tensor):
            t = torch.tensor([t])          # wrap int → 1D tensor
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / half
        )
        args = t[:, None].float() * freqs[None]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

# ── MLP that predicts x0 (clean image) from z_t and t ─────────────────────────
class DiffusionMLP(nn.Module):
    """
    Predicts x_0 (original clean image) given noisy z_t and timestep t.
    Input : z_t (B, C*H*W) + sinusoidal time embedding
    Output: x_0 hat (B, C*H*W)  — same shape as input image
    """
    def __init__(self, img_size=28, channels=1, time_emb_dim=128, hidden_dim=512):
        super().__init__()
        self.img_dim = channels * img_size * img_size  # 784 for MNIST

        self.time_emb = SinusoidalTimeEmbedding(time_emb_dim)
        self.time_proj = nn.Sequential(
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU()
        )

        self.net = nn.Sequential(
            nn.Linear(self.img_dim + time_emb_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.img_dim),  # predicts x_0
            nn.Tanh()                             # clamp output to [-1, 1]
        )

    def forward(self, z_t, t):
        # z_t: (B, C, H, W) — flatten to (B, img_dim)
        B = z_t.shape[0]
        z_flat = z_t.view(B, -1)                  # (B, 784)
        t_emb  = self.time_proj(self.time_emb(t)) # (B, time_emb_dim)
        x      = torch.cat([z_flat, t_emb], dim=-1)
        x0_hat = self.net(x)
        return x0_hat.view(z_t.shape)             # (B, C, H, W)