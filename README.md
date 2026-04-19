# Generative Models from Scratch

Welcome to the Generative Models from Scratch repository! This project features clean, minimalistic, mathematical implementations of three prominent generative modeling architectures tailored for the [MNIST dataset](http://yann.lecun.com/exdb/mnist/):

1. **Denoising Diffusion Probabilistic Models (DDPM)**
2. **Generative Adversarial Networks (GAN)**
3. **Variational Autoencoders (VAE)**

Everything is written from the ground up using **PyTorch**, without relying on external libraries for the heavy lifting of the core algorithms. This makes it an excellent resource for learning and understanding the mathematical foundations of Generative AI.

## 📂 Project Structure

```text
├── DDPM/
│   ├── from_scratch.py  # Diffusion training loop, forward noise process, reverse sampling
│   └── mlp.py           # Sinusoidal time embeddings and the Neural Network for denoising
├── GAN/
│   ├── from_scratch.py  # Minimax objective training loop for Generator and Discriminator
│   └── mlp.py           # Generator and Discriminator MLP architectures
├── VAE/
│   ├── from_scratch.py  # Reparameterization trick, KL-divergence, and training loop
│   └── mlp.py           # Probabilistic Encoder and Decoder MLP architectures
├── requirements.txt
└── README.md
```

## 🛠️ Prerequisites & Setup

Ensure you have Python 3.8+ installed. You can install the required dependencies directly using:

```bash
pip install -r requirements.txt
```

## 🚀 Running the Models

To train any of the models, simply run their respective `from_scratch.py` files. The MNIST dataset will be automatically downloaded into the respective folder upon the first run.

**To run the Diffusion Model:**
```bash
cd DDPM
python from_scratch.py
```

**To run the GAN:**
```bash
cd GAN
python from_scratch.py
```

**To run the VAE:**
```bash
cd VAE
python from_scratch.py
```

## 📝 License

This project is open-source and available for educational purposes.
