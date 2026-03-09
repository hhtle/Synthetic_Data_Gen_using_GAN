import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import joblib
import os

# Data Load (dynamixc) and Preparation for TimeGAN

def create_sliding_windows(data, seq_length):
    x = []
    for i in range(len(data) - seq_length):
        x.append(data[i:(i + seq_length)])
    return np.array(x)

def get_timegan_data(filepath, seq_length=24, train_split=0.8):
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath, index_col=0, parse_dates=True)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    
    # Split train/test data
    split_idx = int(len(df) * train_split)
    train_data = df.iloc[:split_idx]
    test_data = df.iloc[split_idx:]
    # Scaling
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_data)
    test_scaled = scaler.transform(test_data)
    # Sliding Windows
    X_train = create_sliding_windows(train_scaled, seq_length)
    X_test = create_sliding_windows(test_scaled, seq_length)
    # Tensor format
    X_train_tensor = torch.FloatTensor(X_train)
    X_test_tensor = torch.FloatTensor(X_test)
    # DataLoader
    train_loader = DataLoader(TensorDataset(X_train_tensor), batch_size=64, shuffle=True)
    print(f"X_train shape: {X_train.shape} | X_test shape: {X_test.shape}")
    return train_loader, X_test_tensor, scaler, df.shape[1]

# ----------------------------------------------------------------------------------------------
# --------------------- Create TimeGAN model (Generator and Discriminator) ---------------------
# ----------------------------------------------------------------------------------------------
class Embedder(nn.Module):
    """
    The Embedder maps real data sequences into a latent space representation.
    It uses a GRU to capture temporal dependencies and outputs a latent vector for each time step.
    """
    def __init__(self, feature_dim, hidden_dim, latent_dim):
        super().__init__()
        self.gru = nn.GRU(feature_dim, hidden_dim, batch_first=True)
        self.linear = nn.Linear(hidden_dim, latent_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out, _ = self.gru(x)
        return self.sigmoid(self.linear(out)) # real data (X) -> to latent space (H)
    
class Recovery(nn.Module):
    """
    The Recovery network maps the latent space representation back to the original data space.
    It also uses a GRU to capture temporal dependencies and outputs a reconstructed data sequence.
    """
    def __init__(self, latent_dim, hidden_dim, feature_dim):
        super().__init__()
        self.gru = nn.GRU(latent_dim, hidden_dim, batch_first=True)
        self.linear = nn.Linear(hidden_dim, feature_dim)
        # FIX: Remove self.tanh = nn.Tanh()

    def forward(self, h):
        out, _ = self.gru(h)
        # FIX: Just return the linear output so it handles StandardScaler ranges
        return self.linear(out)

class Generator(nn.Module):
    """
    It outputs a synthetic data point in the same feature space as the real data.
    """
    def __init__(self, latent_dim, hidden_dim):
        super().__init__()
        self.gru = nn.GRU(latent_dim, hidden_dim, batch_first=True)
        self.linear = nn.Linear(hidden_dim, latent_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, z):
        out, _ = self.gru(z)
        return self.sigmoid(self.linear(out)) # noise (Z) -> latent space (E_hat)

class Supervisor(nn.Module):
    """
    The Supervisor network takes the latent representation from the Generator and tries to predict the next time step's latent representation.
    This encourages the Generator to capture the temporal dynamics of the data.
    """
    def __init__(self, latent_dim, hidden_dim):
        super().__init__()
        self.gru = nn.GRU(latent_dim, hidden_dim, batch_first=True)
        self.linear = nn.Linear(hidden_dim, latent_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, h):
        out, _ = self.gru(h)
        return self.sigmoid(self.linear(out))

class Discriminator(nn.Module):
    """
    The Discriminator takes in a latent representation (either from the Embedder or the Generator) and tries to distinguish between real and fake sequences.
    It uses a GRU to capture temporal dependencies and outputs the probability of the sequence being real or fake.
    """
    def __init__(self, latent_dim, hidden_dim):
        super().__init__()
        self.gru = nn.GRU(latent_dim, hidden_dim, batch_first=True)
        self.linear = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, h):
        out, _ = self.gru(h)
        # last_step = out[:, -1, :]
        # return self.sigmoid(self.linear(last_step)) # proba of being real (1) or fake (0) in the latent space
        return self.sigmoid(self.linear(out))
    
# ------ Training 
def train_timegan(filepath, seq_length=24, latent_dim=16, hidden_dim=64, epochs=100):
    # Ensure you fix the StandardScaler to MinMaxScaler in your get_timegan_data function!
    train_loader, X_test, scaler, feature_dim = get_timegan_data(filepath, seq_length)
    
    # Initialize networks
    embedder = Embedder(feature_dim, hidden_dim, latent_dim)
    recovery = Recovery(latent_dim, hidden_dim, feature_dim)
    generator = Generator(latent_dim, hidden_dim)
    supervisor = Supervisor(latent_dim, hidden_dim)
    discriminator = Discriminator(latent_dim, hidden_dim)
    
    # Optimizers
    opt_er = optim.Adam(list(embedder.parameters()) + list(recovery.parameters()), lr=0.001)
    opt_gs = optim.Adam(list(generator.parameters()) + list(supervisor.parameters()), lr=0.001)
    opt_d = optim.Adam(discriminator.parameters(), lr=0.001)
    
    # Loss functions
    mse = nn.MSELoss()
    bce = nn.BCELoss()

    print("\n--- Phase 1: Autoencoder Training ---")
    for epoch in range(epochs):
        for X, in train_loader:
            opt_er.zero_grad()
            H = embedder(X)
            X_tilde = recovery(H)
            loss_er = mse(X, X_tilde)
            loss_er.backward()
            opt_er.step()
        if epoch % 20 == 0: 
            print(f"AE Epoch {epoch}/{epochs} | Loss: {loss_er.item():.4f}")

    print("\n--- Phase 2: Supervised Training ---")
    for epoch in range(epochs):
        for X, in train_loader:
            opt_gs.zero_grad()
            H = embedder(X).detach() 
            H_hat_supervise = supervisor(H)
            loss_s = mse(H[:, 1:, :], H_hat_supervise[:, :-1, :]) 
            loss_s.backward()
            opt_gs.step()
        if epoch % 20 == 0: 
            print(f"Sup Epoch {epoch}/{epochs} | Loss: {loss_s.item():.4f}")

    print("\n--- Phase 3: Joint GAN Training ---")
    for epoch in range(epochs):
        for X, in train_loader:
            batch_size = X.size(0)
            
            # -----------------------------------------------------------
            # 1. Train Discriminator
            # -----------------------------------------------------------
            opt_d.zero_grad()
            
            # Real path
            H = embedder(X).detach()
            d_real = discriminator(H)
            
            # Fake path
            Z = torch.randn(batch_size, seq_length, latent_dim)
            E_hat = generator(Z).detach()
            H_hat = supervisor(E_hat).detach()
            d_fake = discriminator(H_hat)
            
            # Discriminator loss
            loss_d_real = bce(d_real, torch.ones_like(d_real))
            loss_d_fake = bce(d_fake, torch.zeros_like(d_fake))
            loss_d = loss_d_real + loss_d_fake
            
            loss_d.backward()
            opt_d.step()
            
            # -----------------------------------------------------------
            # 2. Train Generator, Supervisor, Embedder, and Recovery
            # -----------------------------------------------------------
            opt_gs.zero_grad()
            opt_er.zero_grad()
            
            # --- Adversarial Loss (Generator fooling Discriminator) ---
            Z = torch.randn(batch_size, seq_length, latent_dim)
            E_hat = generator(Z)
            H_hat = supervisor(E_hat)
            d_fake_new = discriminator(H_hat)
            loss_g_u = bce(d_fake_new, torch.ones_like(d_fake_new)) 
            
            # --- Supervised & Reconstruction Loss (on real data) ---
            H_real = embedder(X)
            X_tilde = recovery(H_real)
            H_hat_supervise = supervisor(H_real)
            
            loss_s = mse(H_real[:, 1:, :], H_hat_supervise[:, :-1, :])
            loss_er = mse(X, X_tilde)
            
            # --- Moment Matching Loss (Crucial for preventing mode collapse) ---
            X_hat = recovery(H_hat) # Generated data mapped back to feature space
            
            # Calculate mean and variance over the batch dimension
            mean_real, std_real = torch.mean(X, dim=0), torch.std(X, dim=0)
            mean_fake, std_fake = torch.mean(X_hat, dim=0), torch.std(X_hat, dim=0)
            
            loss_v = mse(mean_real, mean_fake) + mse(std_real, std_fake)
            
            # Combined Loss
            # The paper often weights supervised loss heavily (e.g., 10 or 100)
            supervisor_weight, variance_weight = 8, 10
            loss_g = loss_g_u + (supervisor_weight * loss_s) + (variance_weight * loss_v) + loss_er
            
            loss_g.backward()
            
            # Update all components
            opt_gs.step()
            opt_er.step()
            
        if epoch % 20 == 0: 
            print(f"Joint Epoch {epoch}/{epochs} | D Loss: {loss_d.item():.4f} | G Loss: {loss_g.item():.4f} | V Loss: {loss_v.item():.4f}")

    return generator, supervisor, recovery, scaler, X_test

def generate_timegan_data(generator, supervisor, recovery, scaler, n_samples, seq_length, latent_dim):
    """
    Generates synthetic time-series data using the trained TimeGAN components.
    """
    generator.eval()
    supervisor.eval()
    recovery.eval()
    
    with torch.no_grad():
        # 1. Generate random noise
        Z = torch.randn(n_samples, seq_length, latent_dim)
        
        # 2. Pass through Generator -> Supervisor -> Recovery
        E_hat = generator(Z)
        H_hat = supervisor(E_hat)
        X_synthetic = recovery(H_hat).numpy() # Shape: (n_samples, seq_length, feature_dim)

    # 3. Inverse scale the 3D tensor
    # MinMaxScaler expects 2D array, so we flatten, inverse transform, and reshape
    feature_dim = X_synthetic.shape[-1]
    X_synthetic_2d = X_synthetic.reshape(-1, feature_dim)
    X_synthetic_orig_scale_2d = scaler.inverse_transform(X_synthetic_2d)
    X_synthetic_orig_scale = X_synthetic_orig_scale_2d.reshape(n_samples, seq_length, feature_dim)
    
    # Return networks to train mode
    generator.train()
    supervisor.train()
    recovery.train()
    
    return X_synthetic_orig_scale

def save_timegan_models(generator, supervisor, recovery, scaler, save_dir='Model/weights'):
    """Saves all required components for generation."""
    os.makedirs(save_dir, exist_ok=True)
    torch.save(generator.state_dict(), f'{save_dir}/timegan_generator.pt')
    torch.save(supervisor.state_dict(), f'{save_dir}/timegan_supervisor.pt')
    torch.save(recovery.state_dict(), f'{save_dir}/timegan_recovery.pt')
    joblib.dump(scaler, f'{save_dir}/timegan_scaler.pkl')
    print(f"Models and scaler saved successfully to {save_dir}/")


if __name__ == "__main__":
    data_path = 'Model/Data/df_timegan.csv'
    seq_len = 24
    lat_dim = 16
    
    # Train the model
    gen, sup, rec, fitted_scaler, X_test = train_timegan(data_path, seq_length=seq_len, latent_dim=lat_dim, epochs=100)
    
    # Save the models
    save_timegan_models(gen, sup, rec, fitted_scaler)
    
    # Test the generator method
    n_generate = 500
    synthetic_data = generate_timegan_data(gen, sup, rec, fitted_scaler, n_samples=n_generate, seq_length=seq_len, latent_dim=lat_dim)
    
    print(f"\nGenerated synthetic data shape: {synthetic_data.shape}")