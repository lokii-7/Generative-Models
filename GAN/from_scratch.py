import torch
from mlp import *
from torch.optim import Adam
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

X = DataLoader(
    datasets.MNIST('.', train=True, download=True, transform=transform),
    batch_size=64,
    shuffle=True
)

generator = Generator(100,1,28,28,[256,512])
discriminator = Discriminator(784,[512,256])
optim1 = Adam(generator.parameters(), lr =1e-4)
optim2 = Adam(discriminator.parameters(), lr=1e-4)

epochs = 5

for i in range(epochs):
    for x, _ in X:
        B = x.shape[0]
        z = torch.randn(B,100)
        x_ = generator.forward(z)

        x_r = discriminator(x)   # real
        x_g = discriminator(x_.detach())     # fake — detach so G gets no gradient here

        loss_dis = -1 * (torch.log(x_r+1e-8).mean() + torch.log(1 - x_g+1e-8).mean())

        optim2.zero_grad()
        loss_dis.backward()
        optim2.step()

        # ── Step 2: Update Generator ───────────────────────────
        x_g = discriminator(x_)# re-evaluate without detach

        loss_gen = -torch.log(x_g+1e-8).mean()    
        optim1.zero_grad()
        loss_gen.backward()
        optim1.step()
        
    print(f"Epoch: {i} Loss: {loss_dis}")