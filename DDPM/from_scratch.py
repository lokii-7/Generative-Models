import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import math
import matplotlib.pyplot as plt
from mlp import *

def beta_scheduler(T,s):
    f_0 = math.cos((s/(1+s))*1.57079632679)**2
    beta = [0]
    alpha = [1]
    for t in range(1, T): 
        f_t = math.cos(((t/T + s)/(1+s))*1.57079632679)**2
        a_t = f_t/f_0
        b_t = 1 - (a_t/alpha[t-1])
        alpha.append(a_t)
        beta.append(min(b_t, 0.999))

    return torch.tensor(beta)

def encoder(x, t, alpha_bar):
    # z = [x]
    # for t in range(T):
    #     noise = torch.randn(*z[t].shape)
    #     z.append(torch.sqrt(1-beta)*z[t] + torch.sqrt(beta)*noise)

    a_t = alpha_bar[t]
    noise = torch.randn(*x.shape)

    z_t = torch.sqrt(a_t)*x + torch.sqrt(1-a_t)*noise

    return z_t

def q_prior(z_t,x,t,beta,alpha_bar):
    noise = torch.randn(*x.shape)
    
    alpha_t = alpha_bar[t]
    alpha_tm1 = alpha_bar[t-1]

    z_tm1 = ((1-alpha_tm1)/(1-alpha_t))*(torch.sqrt(1-beta[t])*z_t) + ((torch.sqrt(alpha_tm1)*beta[t])/(1-alpha_t))*x

    z_tm1 += torch.sqrt((beta[t]*(1-alpha_tm1))/(1-alpha_t))*noise

    return z_tm1

def decoder(model,z_t,t):
    # Here, the neural network takes input z_t and outputs z_tm1's mean
    return model.forward(z_t,t)

@torch.no_grad()
def sample(model, T, shape,alpha,beta):
    z_t = torch.randn(*shape)
    for t in range(T,1,-1):
        # z_tm1_ = (1/torch.sqrt(1-beta[t]))*z_t - (beta[t]/(torch.sqrt(1 - beta[T])*torch.sqrt(1-alpha[T])))*model.predict(z_t,t)
        t_batch = torch.full((shape[0]), t, dtype=torch.long)
        a_t = alpha[t]
        a_tm1 = alpha[t-1]
        b_t = beta[t]
        x_0 = decoder(model, z_t,t_batch)
        mu = (1 - a_tm1)*torch.sqrt(1-b_t)*z_t/(1-a_t) + torch.sqrt(a_tm1)*b_t*x_0/(1-a_t)

        if t>0:
            noise = torch.randn_like(*z_t)
            z_t = mu + (b_t * (1-a_tm1)*noise/(1-a_t))
        else:
            z_t = mu
    
    return z_t.clamp(-1,1)



        
s = 0.008
T = 100
beta = beta_scheduler(T,s).clamp(0.0, 0.999)
alpha_bar = torch.cumprod(1 - beta, dim=0)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

X = DataLoader(
    datasets.MNIST('.', train=True, download=True, transform=transform),
    batch_size=64,
    shuffle=True
)

model = DiffusionMLP()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

for i in range(60):
    for x, _ in X:
        B = x.shape[0]
        t_int = int(torch.randint(1,T,(1,)))
        t_batch = torch.full((B,), t_int, dtype=torch.long)
        z_t = encoder(x,t_int,alpha_bar)

        z_tm1 = q_prior(z_t, x,t_int,beta,alpha_bar)
        z_tm1_pred = decoder(model,z_t,t_batch)

        loss = (z_tm1_pred - z_tm1).square().mean()
        
        optimizer.zero_grad()

        loss.backward()

        optimizer.step()
    
    print(f"epoch = {i} loss = {loss}")


samples = sample(model,T,x.shape,alpha_bar, beta)

samples = (samples + 1) / 2

fig, axes = plt.subplots(4, 4, figsize=(6, 6))
for i, ax in enumerate(axes.flatten()):
    ax.imshow(samples[i, 0].numpy(), cmap='gray')
    ax.axis('off')
plt.suptitle("Generated MNIST digits")
plt.tight_layout()
plt.savefig("generated_samples.png")
plt.show()