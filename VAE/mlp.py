import torch
import torch.nn as nn

class VAEEncoder(nn.Module):
    """
    Maps input image x → (mu, log_var) of the latent distribution q(z|x).
    Two separate linear heads for mu and log_var — they must NOT share weights.
    """
    def __init__(self, img_size=28, channels=1, latent_dim=16, hidden_dim=512):
        super().__init__()
        self.img_dim = channels * img_size * img_size  # 784 for MNIST

        # Shared feature extractor
        self.shared = nn.Sequential(
            nn.Linear(self.img_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Two separate heads
        self.mu_head      = nn.Linear(hidden_dim, latent_dim)
        self.log_var_head = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        x = x.view(x.shape[0], -1)     # (B, 784)
        h = self.shared(x)              # (B, hidden_dim)
        mu      = self.mu_head(h)       # (B, latent_dim)
        log_var = self.log_var_head(h)  # (B, latent_dim)
        return mu, log_var


class VAEDecoder(nn.Module):
    """
    Maps latent sample z → reconstructed image x_hat.
    Mirror of the encoder — gradually expands back to image dimensions.
    """
    def __init__(self, img_size=28, channels=1, latent_dim=16, hidden_dim=512):
        super().__init__()
        self.img_shape = (channels, img_size, img_size)
        self.img_dim   = channels * img_size * img_size

        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.img_dim),
            nn.Sigmoid()   # output in [0,1] — matches MNIST pixel range
        )

    def forward(self, z):
        x_hat = self.net(z)                     # (B, 784)
        return x_hat.view(-1, *self.img_shape)  # (B, 1, 28, 28)