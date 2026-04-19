import torch.nn as nn
import torch

class Generator(nn.Module):
    def __init__(self,latent_dim,channel_dim,h,w,hidden_sizes):
        super().__init__()
        img_dim = channel_dim*h*w
        layer_sizes = [latent_dim] + hidden_sizes + [img_dim]
        self.c = channel_dim
        self.h = h
        self.w = w
        layers = []
        for i in range(len(layer_sizes)-1):
            layers.append(nn.Linear(layer_sizes[i],layer_sizes[i+1]))

            if i<(len(layer_sizes)-2):
                layers.append(nn.ReLU())

        layers.append(nn.Tanh())

        self.net = nn.Sequential(*layers)

    def forward(self,x):
        return self.net(x).view(-1,self.c,self.h,self.w)

class Discriminator(nn.Module):
    def __init__(self, img_dim,hidden_sizes,output=1):
        super().__init__()

        self.img_dim = img_dim
        layer_sizes = [img_dim] + hidden_sizes + [output]
        layers = []
        for i in range(len(layer_sizes)-1):
            layers.append(nn.Linear(layer_sizes[i],layer_sizes[i+1]))

            if i < (len(layer_sizes)-2):
                layers.append(nn.LeakyReLU(0.2))

        layers.append(nn.Sigmoid())

        self.net = nn.Sequential(*layers)


    def forward(self,x):
        x_ = x.view(-1,self.img_dim)
        out = self.net(x_)
        return out