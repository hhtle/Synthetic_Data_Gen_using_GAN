"""
FinGAN - Corrected Implementation
Based on: Vuletić et al. (2023), Quantitative Finance
"Fin-GAN: Forecasting and Classifying Financial Time Series via Generative Adversarial Networks"

DATA STRUCTURE (from build_input_data):
  df_fingan has 29 columns:
    {ticker}_Ret           — log return          (7 cols)
    {ticker}_HighStretch   — log(high/close)      (7 cols)
    {ticker}_LowStretch    — log(low/close)       (7 cols)
    {ticker}_Volume_Change — log volume ratio     (7 cols)
    VIX                    — implied volatility   (1 col)

TWO CONDITIONING MODES:
  mode='baseline' : 5 cols  — target ticker's 4 features + VIX
  mode='full'     : 29 cols — all tickers' features (full cross-asset conditioning)
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import grad as torch_grad
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


# ==========================================
# 1. HELPER FUNCTIONS & DATA PREP
# ==========================================

def combine_vectors(x, y, dim=-1):
    return torch.cat((x, y), dim=dim)

def extract_baseline_data(df_fingan: pd.DataFrame, target_ticker: str) -> pd.DataFrame:
    cols_to_keep = [
        col for col in df_fingan.columns
        if target_ticker in col or col == 'VIX'   
    ]
    df_baseline = df_fingan[cols_to_keep].copy()

    if df_baseline.shape[1] != 5:
        raise ValueError(
            f"Expected 5 columns for '{target_ticker}' + VIX, got {df_baseline.shape[1]}.\n"
            f"Columns found: {list(df_baseline.columns)}\n"
            f"All available columns: {list(df_fingan.columns)}"
        )

    ret_cols   = [c for c in df_baseline.columns if c.lower().endswith('_ret')]
    other_cols = [c for c in df_baseline.columns if c not in ret_cols]

    if len(ret_cols) != 1:
        raise ValueError(
            f"Expected exactly 1 return column ending in '_Ret', found: {ret_cols}\n"
        )
    return df_baseline[ret_cols + other_cols]

def extract_full_data(df_fingan: pd.DataFrame, target_ticker: str) -> tuple:
    ret_col = f"{target_ticker}_Ret"
    if ret_col not in df_fingan.columns:
        available = [c for c in df_fingan.columns if c.endswith('_Ret')]
        raise ValueError(
            f"Column '{ret_col}' not found.\n"
            f"Available return columns: {available}"
        )

    df_cond   = df_fingan.copy()                          
    target    = df_fingan[[ret_col]].copy()               
    return df_cond, target

def clean_and_validate(df: pd.DataFrame) -> pd.DataFrame:
    n_inf = np.isinf(df.values).sum()
    n_nan = df.isna().sum().sum()

    if n_inf > 0 or n_nan > 0:
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.ffill().bfill()
        remaining = df.isna().sum().sum()
        if remaining > 0:
            raise ValueError(f"{remaining} NaN values remain after ffill/bfill.")
        print(f"   Cleaned successfully. Shape unchanged: {df.shape}")

    col_stds  = df.std()
    zero_cols = col_stds[col_stds < 1e-6].index.tolist()
    if zero_cols:
        raise ValueError(f"Near-zero variance in columns: {zero_cols}.")

    print(f"Data validation passed | shape={df.shape} | target_std={df.iloc[:, 0].std():.6f}")
    return df

def load_and_prep_data(filepath: str, target_ticker: str,
                       mode: str = 'full',       
                       seq_len: int = 10,
                       train_ratio: float = 0.8):
    df_full = pd.read_csv(filepath, index_col=0, parse_dates=True)
    df_full = clean_and_validate(df_full)

    if mode == 'baseline':
        df_cond_frame = extract_baseline_data(df_full, target_ticker)
        cond_data     = df_cond_frame.values
        target_data   = df_cond_frame.iloc[:, 0].values.reshape(-1, 1)
    elif mode == 'full':
        df_cond_frame, df_target = extract_full_data(df_full, target_ticker)
        cond_data   = df_cond_frame.values
        target_data = df_target.values
    else:
        raise ValueError(f"mode must be 'baseline' or 'full'")

    cond_dim = cond_data.shape[1]

    split_idx = int(len(cond_data) * train_ratio)
    cond_mean = torch.tensor(np.mean(cond_data[:split_idx],   axis=0), dtype=torch.float32)
    cond_std  = torch.tensor(np.std(cond_data[:split_idx],    axis=0) + 1e-8, dtype=torch.float32)
    tgt_mean  = torch.tensor(np.mean(target_data[:split_idx], axis=0), dtype=torch.float32)
    tgt_std   = torch.tensor(np.std(target_data[:split_idx],  axis=0) + 1e-8, dtype=torch.float32)

    X, Y = [], []
    for i in range(len(cond_data) - seq_len):
        X.append(cond_data[i: i + seq_len])    
        Y.append(target_data[i + seq_len])      

    X = torch.tensor(np.array(X), dtype=torch.float32)   
    Y = torch.tensor(np.array(Y), dtype=torch.float32)   

    split = int(len(X) * train_ratio)
    print(f"Mode='{mode}' | cond_dim={cond_dim} | train={split} | test={len(X)-split}")
    return (X[:split], Y[:split], X[split:], Y[split:],
            cond_mean, cond_std, tgt_mean, tgt_std, cond_dim)


# ==========================================
# 2. NETWORK ARCHITECTURES
# ==========================================

class Generator(nn.Module):
    def __init__(self, noise_dim, cond_dim, hidden_dim, output_dim,
                 cond_mean, cond_std, target_mean, target_std):
        super().__init__()
        self.noise_dim  = noise_dim
        self.hidden_dim = hidden_dim
        self.register_buffer('cond_mean',   cond_mean)
        self.register_buffer('cond_std',    cond_std)
        self.register_buffer('target_mean', target_mean)
        self.register_buffer('target_std',  target_std)

        self.lstm = nn.LSTM(input_size=cond_dim + noise_dim, hidden_size=hidden_dim,
                            num_layers=2, dropout=0.1, batch_first=True)
        
        nn.init.xavier_normal_(self.lstm.weight_ih_l0)
        nn.init.orthogonal_(self.lstm.weight_hh_l0)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), 
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, condition):
        B, seq_len, _ = condition.size()
        cond_norm = (condition - self.cond_mean) / self.cond_std
        noise = torch.randn(B, seq_len, self.noise_dim, device=condition.device)
        lstm_in = torch.cat([cond_norm, noise], dim=-1)
        
        out, _ = self.lstm(lstm_in)
        h_last = out[:, -1, :] 
        
        out = self.mlp(h_last)
        return out * self.target_std + self.target_mean


class Discriminator(nn.Module):
    def __init__(self, cond_dim, seq_len, hidden_dim,
                 cond_mean, cond_std, target_mean, target_std):
        super().__init__()
        self.cond_dim  = cond_dim
        self.seq_len   = seq_len
        self.register_buffer('cond_mean',   cond_mean)
        self.register_buffer('cond_std',    cond_std)
        self.register_buffer('target_mean', target_mean)
        self.register_buffer('target_std',  target_std)

        self.lstm = nn.LSTM(input_size=cond_dim, hidden_size=hidden_dim,
                            num_layers=1, batch_first=True)

        self.mlp = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(hidden_dim + 1, hidden_dim // 2)),
            nn.LeakyReLU(0.2),
            nn.utils.spectral_norm(nn.Linear(hidden_dim // 2, 1)),
        )

    def forward(self, condition, target, h_0=None, c_0=None):
        B = condition.size(0)
        cond_norm   = (condition - self.cond_mean) / self.cond_std     
        target_norm = (target    - self.target_mean) / self.target_std  
        
        out, _ = self.lstm(cond_norm)
        h_last = out[:, -1, :] 
        
        combined = torch.cat([h_last, target_norm], dim=-1)       
        return self.mlp(combined)
    

# ==========================================
# 3. WGAN-GP GRADIENT PENALTY
# ==========================================

def gradient_penalty(netD, real_cond, real_target, fake_target, device):
    B     = real_target.size(0)
    alpha = torch.rand(B, 1, device=device)
    interpolated = (alpha * real_target + (1 - alpha) * fake_target).requires_grad_(True)
    d_interp = netD(real_cond, interpolated)
    grads = torch_grad(
        outputs=d_interp, inputs=interpolated,
        grad_outputs=torch.ones_like(d_interp),
        create_graph=True, retain_graph=True
    )[0]
    return ((grads.norm(2, dim=1) - 1) ** 2).mean()


# ==========================================
# 4. ECONOMICS LOSS (The Flatline Killer)
# ==========================================

class EconomicsLoss(nn.Module):
    def __init__(self, lambda_mse=0.1, lambda_dir=1.0, lambda_var=5.0):
        super().__init__()
        self.mse = nn.MSELoss()
        self.lambda_mse = lambda_mse  
        self.lambda_dir = lambda_dir  
        self.lambda_var = lambda_var  # The safe fix for low volatility

    def forward(self, y_true, y_pred):
        # 1. Soft MSE (keeps it anchored)
        std_t = torch.std(y_true) + 1e-8
        loss_mse = self.mse(y_pred / std_t, y_true / std_t)
        
        # 2. Directional Penalty (From FinGAN paper)
        dir_penalty = torch.mean(torch.relu(-y_true * y_pred))
        
        # 3. Variance Penalty (Forces fake_return_std up to 0.0135)
        # Because this only looks at batch spread, it works safely with shuffle=True
        std_p = torch.std(y_pred) + 1e-8
        loss_var = torch.abs((std_p / std_t) - 1.0)
        
        return (self.lambda_mse * loss_mse) + \
               (self.lambda_dir * dir_penalty) + \
               (self.lambda_var * loss_var)
    
# ==========================================
# 5. EVALUATION METRICS
# ==========================================

def directional_accuracy(y_true, y_pred):
    return float(np.mean(np.sign(y_true.squeeze()) == np.sign(y_pred.squeeze())))

def annualised_sharpe(returns, periods_per_year=252):
    std = returns.std()
    return float((returns.mean() / (std + 1e-8)) * np.sqrt(periods_per_year))

def stylized_facts(real, fake):
    r, f   = real.squeeze(), fake.squeeze()
    acf1   = lambda x: np.corrcoef(x[:-1], x[1:])[0, 1]
    return {
        'real_kurtosis':        float(stats.kurtosis(r)),
        'fake_kurtosis':        float(stats.kurtosis(f)),
        'real_skew':            float(stats.skew(r)),
        'fake_skew':            float(stats.skew(f)),
        'real_acf1_returns':    float(acf1(r)),
        'fake_acf1_returns':    float(acf1(f)),
        'real_acf1_sq_returns': float(acf1(r ** 2)),
        'fake_acf1_sq_returns': float(acf1(f ** 2)),
    }

def evaluate_model(netG, X_test, Y_test, device, n_samples=50):
    netG.eval()
    all_preds = []
    with torch.no_grad():
        X_dev = X_test.to(device)
        for _ in range(n_samples):
            all_preds.append(netG(X_dev).cpu().numpy())

    all_preds = np.array(all_preds)                    
    y_true    = Y_test.numpy()
    
    # Calculate coverage bounds across all 50 paths (This was correct)
    lower     = np.percentile(all_preds, 5,  axis=0)
    upper     = np.percentile(all_preds, 95, axis=0)
    coverage  = float(np.mean((y_true >= lower) & (y_true <= upper)))

    # THE FIX: Evaluate stylized facts on ONE single path, not the mean!
    # Averaging paths destroys the variance and inflates autocorrelation.
    single_path = all_preds[0] 

    fake_std = float(single_path.std())
    real_std = float(y_true.std())
    
    if fake_std < 1e-4:
        print(f"  WARNING: fake_std={fake_std:.6f} << real_std={real_std:.6f} -- variance collapse.")

    results = {
        'directional_accuracy': directional_accuracy(y_true, single_path),
        'real_sharpe':          annualised_sharpe(y_true),
        'generated_sharpe':     annualised_sharpe(single_path),
        'real_return_std':      real_std,
        'fake_return_std':      fake_std,
        'coverage_90pct':       coverage,
        **stylized_facts(y_true, single_path),
    }
    netG.train()
    return results, single_path

# ==========================================
# 6. TRAINING LOOP
# ==========================================

def train_model(
    filepath      = 'Model/Data/df_fingan.csv',
    target_ticker = 'SPX',              
    mode          = 'full',             
    epochs        = 200,
    batch_size    = 64,
    seq_len       = 10,
    noise_dim     = 16,           
    hidden_dim    = 64,
    lr_g          = 1e-4,
    lr_d          = 1e-4,
    n_critic      = 5,
    lambda_gp     = 10.0,           
    clip_grad     = 1.0,
    train_ratio   = 0.8,
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on {device} | mode='{mode}'")

    (X_train, Y_train, X_test, Y_test,
     cond_mean, cond_std, tgt_mean, tgt_std, cond_dim) = load_and_prep_data(
        filepath, target_ticker, mode, seq_len, train_ratio
    )

    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_train, Y_train),
        batch_size=batch_size, shuffle=False, drop_last=True
    )

    netG = Generator(noise_dim, cond_dim, hidden_dim, 1,
                     cond_mean, cond_std, tgt_mean, tgt_std).to(device)
    netD = Discriminator(cond_dim, seq_len, hidden_dim,   
                         cond_mean, cond_std, tgt_mean, tgt_std).to(device)

    optG = optim.Adam(netG.parameters(), lr=lr_g, betas=(0.5, 0.9))
    optD = optim.Adam(netD.parameters(), lr=lr_d, betas=(0.5, 0.9))
    
    # econ = EconomicsLoss(lambda_mse=1.0, lambda_dir=5.0, lambda_var=5.0)
    # econ = EconomicsLoss(lambda_mse=0.1, lambda_dir=1.0, lambda_var=5.0)
    econ = EconomicsLoss(lambda_mse=0.1, lambda_dir=3.0, lambda_var=5.0)

    for epoch in range(1, epochs + 1):
        epoch_g_loss = epoch_d_loss = 0.0

        for batch_idx, (cond, real_target) in enumerate(train_loader):
            cond, real_target = cond.to(device), real_target.to(device)

            # ── Discriminator Phase ───────────────────────────────────────────
            for _ in range(n_critic):
                optD.zero_grad()
                fake_target = netG(cond).detach()
                
                score_real  = netD(cond, real_target)
                score_fake  = netD(cond, fake_target)
                gp          = gradient_penalty(netD, cond, real_target, fake_target, device)
                
                loss_d      = score_fake.mean() - score_real.mean() + lambda_gp * gp
                loss_d.backward()
                nn.utils.clip_grad_norm_(netD.parameters(), clip_grad)  
                optD.step()
                
            epoch_d_loss += loss_d.item()

# ── Generator Phase ───────────────────────────────────────────────
            optG.zero_grad()
            
            # 1. First pass
            fake_target_1 = netG(cond)
            score_fake  = netD(cond, fake_target_1)
            
            # 2. Standard WGAN Loss
            loss_g_wgan = -score_fake.mean()
            
            # 3. Vuletić Economics-Driven Loss (Directional Penalty)
            loss_g_econ = econ(real_target, fake_target_1)
            
            # 4. Total Generator Loss (Strictly matching the 2023 paper)
            loss_g = loss_g_wgan + loss_g_econ 
            
            loss_g.backward()
            nn.utils.clip_grad_norm_(netG.parameters(), clip_grad)      
            optG.step()
            
            epoch_g_loss += loss_g.item()
        # ── Logging ───────────────────────────────────────────────────────────
        if epoch % 10 == 0:
            nb = len(train_loader)
            print(f"Epoch [{epoch:3d}/{epochs}] "
                  f"| D: {epoch_d_loss/nb:+.4f} | G: {epoch_g_loss/nb:+.4f}")

        if epoch == epochs // 2:
            res, _ = evaluate_model(netG, X_test, Y_test, device)
            print(f"\n── Mid-training eval (epoch {epoch}) ──")
            for k, v in res.items():
                print(f"  {k:<30s}: {v:.4f}")
            print()

    print("\n Final Evaluation")
    results, _ = evaluate_model(netG, X_test, Y_test, device)
    for k, v in results.items():
        print(f"  {k:<30s}: {v:.4f}")

    suffix = f"_{mode}_{target_ticker}"
    torch.save(netG.state_dict(), f'fingan_generator{suffix}.pth')
    torch.save(netD.state_dict(), f'fingan_discriminator{suffix}.pth')
    print(f"\nModels saved as fingan_*{suffix}.pth")
    return netG, netD, results


if __name__ == "__main__":
    train_model(
        filepath='Model/Data/df_fingan.csv',
        target_ticker='S&P 500',
        mode='full', 
    )