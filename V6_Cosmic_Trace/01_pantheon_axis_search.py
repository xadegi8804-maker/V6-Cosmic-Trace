"""
01_pantheon_axis_search.py

Step 1 of the V3 Cosmic Trace Project analysis pipeline.
This script loads the Pantheon+ supernova dataset, computes residuals relative 
to a fiducial LCDM cosmology, and performs a full-sky grid search to determine 
the reference dipole axis and the exponential attenuation scale (rc).
"""

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import curve_fit, minimize

# ==========================================
# 1. Cosmological Constants & Parameters
# ==========================================
H0 = 70.0               # km/s/Mpc
OMEGA_M = 0.3
OMEGA_L = 0.7
C_KM_S = 299792.458     # Speed of light in km/s

def lcdm_integrand(z):
    """Integrand for the luminosity distance in a flat LCDM universe."""
    return 1.0 / np.sqrt(OMEGA_M * (1 + z)**3 + OMEGA_L)

def luminosity_distance(z):
    """Calculate luminosity distance d_L(z) in Mpc."""
    integral, _ = quad(lcdm_integrand, 0, z)
    return (1 + z) * (C_KM_S / H0) * integral

def distance_modulus_lcdm(z):
    """Calculate theoretical distance modulus mu_LCDM(z)."""
    dL_mpc = luminosity_distance(z)
    dL_pc = dL_mpc * 1e6
    return 5.0 * np.log10(dL_pc / 10.0)

def sph2cart(l_deg, b_deg):
    """Convert Galactic coordinates (l, b) in degrees to Cartesian unit vector."""
    l_rad = np.radians(l_deg)
    b_rad = np.radians(b_deg)
    return np.array([
        np.cos(b_rad) * np.cos(l_rad),
        np.cos(b_rad) * np.sin(l_rad),
        np.sin(b_rad)
    ])

def dipole_model(X, A0, zc):
    """
    Exponentially attenuated dipole model.
    X is a tuple containing (r_dot_n, z).
    """
    r_dot_n, z = X
    return A0 * np.exp(-z / zc) * r_dot_n

# ==========================================
# 2. Data Loading & Preprocessing
# ==========================================
def load_and_preprocess_pantheon(filepath="data/pantheon_plus.csv"):
    """
    Load Pantheon+ data and compute distance modulus residuals.
    Expects columns: ['z', 'mu', 'sigma_mu', 'l', 'b']
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: {filepath} not found. Please download from VizieR to data/ directory.")
        return None

    # Calculate mu_LCDM and residual Delta_mu
    df['mu_lcdm'] = df['z'].apply(distance_modulus_lcdm)
    df['delta_mu'] = df['mu'] - df['mu_lcdm']
    
    # Pre-compute unit vectors for all supernovae
    r_hats = np.array([sph2cart(l, b) for l, b in zip(df['l'], df['b'])])
    
    return df, r_hats

# ==========================================
# 3. Full-Sky Grid Search (Dipole Axis)
# ==========================================
def perform_grid_search(df, r_hats):
    """
    Perform a 1-degree resolution full-sky grid search (360x180 = 64,800 axes).
    """
    print("Starting 1-degree full-sky grid search (64,800 axes)...")
    best_chi2 = np.inf
    best_axis_lb = (0, 0)
    best_params = (0, 0)

    z_vals = df['z'].values
    delta_mu = df['delta_mu'].values
    sigma_mu = df['sigma_mu'].values

    # 1-degree resolution grid
    for l_deg in range(0, 360, 1):
        for b_deg in range(-90, 90, 1):
            n_hat = sph2cart(l_deg, b_deg)
            r_dot_n = np.dot(r_hats, n_hat)
            
            X_data = (r_dot_n, z_vals)
            
            try:
                # Jointly fit A0 and zc
                popt, _ = curve_fit(
                    dipole_model, X_data, delta_mu, 
                    sigma=sigma_mu, absolute_sigma=True,
                    p0=[0.0, 0.05], bounds=([-np.inf, 0.001], [np.inf, 1.0]),
                    ftol=1e-8, xtol=1e-8
                )
                
                # Calculate chi-squared
                residuals = delta_mu - dipole_model(X_data, *popt)
                chi2 = np.sum((residuals / sigma_mu)**2)
                
                if chi2 < best_chi2:
                    best_chi2 = chi2
                    best_axis_lb = (l_deg, b_deg)
                    best_params = popt
            except RuntimeError:
                pass # Skip if curve_fit fails to converge
                
    print(f"Grid Search Complete.")
    print(f"Best-fit Axis (l, b): {best_axis_lb}")
    print(f"A0 = {best_params[0]:.4f}, zc = {best_params[1]:.4f}")
    
    return best_axis_lb, best_params

# ==========================================
# 4. Attenuation Scale (rc) Derivation
# ==========================================
def fit_attenuation_scale(df, r_hats, best_axis_lb):
    """
    Bin supernovae in Delta_z = 0.01 and fit exponential decay scale.
    """
    print("\nFitting attenuation scale in Delta_z = 0.01 bins...")
    n_hat = sph2cart(best_axis_lb[0], best_axis_lb[1])
    df['r_dot_n'] = np.dot(r_hats, n_hat)
    
    # Create z-bins
    z_bins = np.arange(0, df['z'].max() + 0.01, 0.01)
    df['z_bin'] = pd.cut(df['z'], bins=z_bins)
    
    bin_centers = []
    amplitudes = []
    amp_errors = []
    
    for name, group in df.groupby('z_bin', observed=False):
        if len(group) > 5: # Require minimum number of SNe per bin
            z_mid = group['z'].mean()
            # Simple weighted linear regression for amplitude A in this bin
            # Delta_mu = A * (r_dot_n)
            w = 1.0 / group['sigma_mu']**2
            x = group['r_dot_n']
            y = group['delta_mu']
            
            A_hat = np.sum(w * x * y) / np.sum(w * x**2)
            sigma_A = np.sqrt(1.0 / np.sum(w * x**2))
            
            bin_centers.append(z_mid)
            amplitudes.append(A_hat)
            amp_errors.append(sigma_A)
            
    # Fit exponential A(z) = A0 * exp(-z / zc)
    def exp_decay(z, A0, zc):
        return A0 * np.exp(-z / zc)
        
    popt, _ = curve_fit(
        exp_decay, bin_centers, amplitudes, 
        sigma=amp_errors, absolute_sigma=True,
        p0=[0.1, 0.05], ftol=1e-8
    )
    
    A0_fit, zc_fit = popt
    rc_mpc = (C_KM_S / H0) * zc_fit
    
    print(f"Binned Decay Scale zc: {zc_fit:.4f}")
    print(f"Physical Attenuation Scale rc: {rc_mpc:.1f} Mpc")
    
    return rc_mpc

# ==========================================
# Main Execution Block
# ==========================================
if __name__ == "__main__":
    result = load_and_preprocess_pantheon("data/pantheon_plus.csv")
    if result is not None:
        pantheon_df, pantheon_r_hats = result
        
        # Stage 1: Find the axis
        best_lb, best_p = perform_grid_search(pantheon_df, pantheon_r_hats)
        
        # Stage 2: Determine physical attenuation scale
        rc = fit_attenuation_scale(pantheon_df, pantheon_r_hats, best_lb)
        
        print("\n==================================================")
        print("PRE-REGISTERED PARAMETERS FOR MASS TRACER ANALYSIS:")
        print(f"Reference Axis (l, b): {best_lb}")
        print(f"Attenuation Scale rc : {rc:.1f} Mpc")
        print("==================================================")