"""
This script implements a Generative Adversarial Network (GAN) to generate synthetic financial time series data based on historical closing prices of major indices. 
The GAN consists of a generator that creates fake sequences of returns and a discriminator that tries to distinguish between real and fake sequences. 
The script includes data fetching, preprocessing, model building, training, and generating new synthetic trajectories.

Author: Hannah Tollié
"""
# Import necessary libraries
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os
np.random.seed(42)

def load_and_scale_data(file_path: str = 'Data/df_gan.csv', train_split: float = 0.8):
    """
    Args:
        file_path (str, optional): File path to data training for a simple GAN. Defaults to 'Data/df_gan.csv'.
        train_split (float, optional): Training Split. Defaults to 0.8.

    Returns:
        dataloader: DataLoader for the training data
        scaler: Fitted MinMaxScaler object (fitted on test data only)
        feature_dim: Number of features in the dataset
        X_test: Scaled test data (for evaluation)
    """
    # Load data
    df = pd.read_csv(file_path, index_col=0, parse_dates=True)
    # Split data
    split_idx = int(len(df) * train_split)
    df_train, df_test = df.iloc[:split_idx], df.iloc[split_idx:]
    # Scale data (train scaler on test only)
    scaler = MinMaxScaler(feature_range = (-1,1))
    train_data = scaler.fit_transform(df_train)
    test_data = scaler.transform(df_test)
    # Convert inputs into Tensor
    X_train = torch.FloatTensor(train_data)
    # Create DataLoader
    dataset = TensorDataset(X_train)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
    X_test_original = torch.FloatTensor(df_test.values)
    return dataloader, scaler, df.shape[1], X_test_original

# ----------------------------------------------------------------------------------------------
# ----------------------- Create GAN model (Generator and Discriminator) -----------------------
# ----------------------------------------------------------------------------------------------
class Generator(nn.Module):
    """
    A simple MLP-based Generator taking a random noise from latent space.
    It outputs a synthetic data point in the same feature space as the real data.
    """
    def __init__(self, latent_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
            nn.Tanh()
        )

    def forward(self, z):
        return self.net(z)

    def generate(self, n_samples: int, scaler: MinMaxScaler, device='cpu') -> np.ndarray:
        """
        Generate n_samples synthetic return rows in ORIGINAL return scale.
        Called by the evaluation notebook — same interface as FinGAN/TimeGAN.

        Returns:
          np.ndarray of shape (n_samples, feature_dim) in original return scale
        """
        self.eval()
        with torch.no_grad():
            z    = torch.randn(n_samples, self.net[0].in_features, device=device)
            fake = self.forward(z).cpu().numpy()            # still in [-1, 1]
        # Inverse-transform back to original return scale
        fake_original = scaler.inverse_transform(fake)
        self.train()
        return fake_original

class Discriminator(nn.Module):
    """
    A simple MLP-based Discriminator that takes in a data point (either real or fake).
    It outputs the probability of it being Real (1) or Fake (0). 
    """
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LeakyReLU(0.2), # standard for GAN discriminators
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid() # probability of being real
        )

    def forward(self, x):
        return self.net(x)
    
def train_gan(filepath, epochs=1000, latent_dim=32, save_path:  str = 'gan_generator.pth'):
    """
    Train a simple GAN on the provided dataset.
    Args:
    - filepath: Path to the CSV file containing the training data.
    - epochs: Number of training epochs.
    - latent_dim: Dimension of the random noise vector fed to the Generator.
    Returns:
    - generator: The trained Generator model.
    - scaler: The fitted MinMaxScaler (fitted on test data only).
    - X_test: The scaled test data.
    """
    # Setup for the data
    dataloader, scaler, feature_dim, X_test = load_and_scale_data(filepath)
    
    # Model initialisation
    generator = Generator(latent_dim, feature_dim)
    discriminator = Discriminator(feature_dim)
    
    # Loss and optimizers initialisation
    criterion = nn.BCELoss() # binary cross entropy
    lr = 0.0002
    opt_g = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
    
    print("\nStarting GAN Training...")
    
    for epoch in range(epochs):
        for batch_idx, (real_data,) in enumerate(dataloader):
            batch_size = real_data.size(0)
            
            # Labels creation: 1 (real), 0 (fake)
            real_labels = torch.ones(batch_size, 1)
            fake_labels = torch.zeros(batch_size, 1)
            
            # --------------------- Train Discriminator ---------------------
            opt_d.zero_grad()
            # real data eval
            pred_real = discriminator(real_data)
            loss_d_real = criterion(pred_real, real_labels)
            #fake data eval
            z = torch.randn(batch_size, latent_dim)
            fake_data = generator(z)
            pred_fake = discriminator(fake_data.detach()) # G doesn't update
            loss_d_fake = criterion(pred_fake, fake_labels)
            # next step
            loss_d = loss_d_real + loss_d_fake
            loss_d.backward()
            opt_d.step()
            
            # --------------------- Train Generator ---------------------
            opt_g.zero_grad()
            # gen loss on fake data (dicrim want to makes it believe it is real data)
            pred_fake_for_g = discriminator(fake_data)
            loss_g = criterion(pred_fake_for_g, real_labels)
            #next step
            loss_g.backward()
            opt_g.step()
        
        if epoch % 100 == 0:
            # D(x) is confidence that real is real. D(G(z)) is confidence that fake is real.
            # We want both as close as 1/2 as possible at the end of training.
            dx = pred_real.mean().item()
            dgz = pred_fake_for_g.mean().item()
            print(f"Epoch [{epoch}/{epochs}] | Loss D: {loss_d.item():.4f} | Loss G: {loss_g.item():.4f} | D(x): {dx:.4f} | D(G(z)): {dgz:.4f}")

    print("\nTraining Complete")
    torch.save({
        'generator_state':  generator.state_dict(),
        'latent_dim':       latent_dim,
        'feature_dim':      feature_dim,
    }, save_path)
    
    print(f"Generator saved: {save_path}")

    return generator, scaler, X_test

def load_generator(save_path: str = 'gan_generator.pth') -> Generator:
    """Load a previously trained generator. Used by the evaluation notebook."""
    checkpoint  = torch.load(save_path, map_location='cpu')
    generator   = Generator(checkpoint['latent_dim'], checkpoint['feature_dim'])
    generator.load_state_dict(checkpoint['generator_state'])
    generator.eval()
    return generator

if __name__ == "__main__":
    data_path = 'Model/Data/df_gan.csv'
    if not os.path.exists(data_path):
        data_path = 'Model/Data/df_gan.csv'  
    
    trained_generator, fitted_scaler, X_test = train_gan(
        filepath=data_path,
        epochs=1000,
        save_path='Model/gan_generator.pth'
    )