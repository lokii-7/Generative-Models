import torch
from mlp import *
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def loss_function(x, x_pred, mu, log_var,epoch):
    kl_weight = min(1.0, epoch / 10)
    loss = (x_pred - x).square().mean() - kl_weight*(0.5*torch.mean(1 + log_var - torch.square(mu) - torch.exp(log_var)))
    return loss

# Here MNIST's dataset will be there
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

X = DataLoader(
    datasets.MNIST('.', train=True, download=True, transform=transform),
    batch_size=64,
    shuffle=True
)

encoder = VAEEncoder()
decoder = VAEDecoder()
optimizer1 = torch.optim.Adam(encoder.parameters(), lr=1e-4)
optimizer2 = torch.optim.Adam(decoder.parameters(), lr=1e-4)

epochs = 5
for i in range(epochs):
    for x, _ in X:

        mu, log_var = encoder.forward(x)

        std = torch.sqrt(torch.exp(log_var))
        noise = torch.randn(*std.shape)

        z_ = mu + std*noise


        x_hat = decoder.forward(z_)

        loss = loss_function(x,x_hat,mu,log_var,i)

        optimizer1.zero_grad()
        optimizer2.zero_grad()

        loss.backward()

        optimizer1.step()
        optimizer2.step()
    print(f"epoch {i} : loss = {loss}")