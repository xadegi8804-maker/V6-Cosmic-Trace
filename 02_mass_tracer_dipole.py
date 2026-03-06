"""
02_mass_tracer_dipole.py

Step 2 of the V3 Cosmic Trace Project analysis pipeline.
This script applies the pre-registered Pantheon+ axis and attenuation scale (rc)
to the Cosmicflows-4 (CF4) and 6dFGSv peculiar velocity catalogues to estimate 
the kinematic mass response (V0) and fit-improvement statistics (Delta-chi^2).
"""

import numpy as np
import pandas as pd
from numpy.linalg import inv, norm

# ==========================================
# 1. Pre-Registered Parameters (From Step 1)
# ==========================================
PANTHEON_L = 270.0      # degrees
PANTHEON_B = 30.0       # degrees
RC_MPC = 240.0          # Mpc
H0 = 70.0               # km/s/Mpc
C_KM_S = 299792.458     # Speed of light in km/s
SIGMA_STAR = 250.0      # km/s (Intrinsic small-scale dispersion)

def sph2cart(l_deg, b_deg):
    """Convert Galactic coordinates to Cartesian unit vector."""
    l_rad = np.radians(l_deg)
    b_rad = np.radians(b_deg)
    return np.array([
        np.cos(b_rad) * np.cos(l_rad),
        np.cos(b_rad) * np.sin(l_rad),
        np.sin(b_rad)
    ])

# Fixed Pantheon Axis
N_HAT = sph2cart(PANTHEON_L, PANTHEON_B)

# ==========================================
# 2. CF4 Analysis (Velocity Space)
# ==========================================
def analyze_cf4(filepath="data/cf4_groups.csv"):
    print("--- 1. Analyzing Cosmicflows-4 (CF4) in Velocity Space ---")
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: {filepath} not found. Ensure CF4 data is in data/ directory.")
        return

    # Selection: 0 < z < 0.05
    z_cmb = df['Vcmb'] / C_KM_S
    mask = (z_cmb > 0) & (z_cmb < 0.05)
    df_sel = df[mask].copy()
    print(f"CF4 Selected Sample Size: N = {len(df_sel)}")

    # Error Model
    # sigma_v,DM = (ln10 / 5) * H0 * D * sigma_DM
    sigma_v_dm = (np.log(10) / 5.0) * H0 * df_sel['Dist'] * df_sel['e_DMav']
    sigma_v_total = np.sqrt(SIGMA_STAR**2 + sigma_v_dm**2)
    W = 1.0 / (sigma_v_total**2)

    # Unit vectors
    r_hats = np.array([sph2cart(l, b) for l, b in zip(df_sel['GLON'], df_sel['GLAT'])])
    
    # Projection factor x_i = exp(-D_i / rc) * (n_hat . r_hat_i)
    r_dot_n = np.dot(r_hats, N_HAT)
    x_i = np.exp(-df_sel['Dist'] / RC_MPC) * r_dot_n

    # Dipole Estimator (Weighted Least-Squares)
    v_i = df_sel['Vpec']
    V0_hat = np.sum(W * v_i * x_i) / np.sum(W * x_i**2)

    # Chi-squared statistics
    chi2_null = np.sum(W * v_i**2)
    chi2_best = np.sum(W * (v_i - V0_hat * x_i)**2)
    delta_chi2 = chi2_null - chi2_best

    # Bulk Flow Estimator
    M = np.zeros((3, 3))
    b_vec = np.zeros(3)
    for w_i, r_i, v in zip(W, r_hats, v_i):
        M += w_i * np.outer(r_i, r_i)
        b_vec += w_i * v * r_i
        
    U_vec = inv(M) @ b_vec
    cos_psi = np.dot(U_vec, N_HAT) / norm(U_vec)

    print(f"CF4 Dipole Amplitude (V0): {V0_hat:.2f} km/s")
    print(f"CF4 Fit Improvement (Delta-chi^2): {delta_chi2:.2f}")
    print(f"CF4 Null chi^2: {chi2_null:.2f}, Best chi^2: {chi2_best:.2f}")
    print(f"Bulk Flow Alignment (cos psi): {cos_psi:.4f}")
    print("-" * 60)

# ==========================================
# 3. 6dFGSv Analysis (eta Space)
# ==========================================
def analyze_6dfgsv(filepath="data/6dfgsv.csv"):
    print("\n--- 2. Analyzing 6dFGSv in eta-Space ---")
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: {filepath} not found. Ensure 6dFGSv data is in data/ directory.")
        return

    # Redshift selection (z < 0.05) using group-corrected velocity
    z_gr = df['czgr'] / C_KM_S
    mask = (z_gr > 0) & (z_gr < 0.05)
    df_sel = df[mask].copy()
    print(f"6dFGSv Selected Sample Size: N = {len(df_sel)}")

    # Approximation for distances: D_i = c*z_gr / H0
    D_i = df_sel['czgr'] / H0
    
    # Unit vectors
    r_hats = np.array([sph2cart(ra, dec) for ra, dec in zip(df_sel['RAJ2000'], df_sel['DEJ2000'])])
    r_dot_n = np.dot(r_hats, N_HAT)

    # Note: For 6dFGSv, to directly compute Delta-chi^2 for the given axis,
    # we fit V0 in eta-space using a 1D optimization or direct analytical solution.
    # eta_model_i = [V0 / (ln10 * cz_i)] * exp(-D_i / rc) * (n_hat . r_hat_i)
    
    sigma_eta = df_sel['e_log(Dz/DH)']
    eta_obs = df_sel['log(Dz/DH)']
    
    # Basis vector for eta projection: x_eta_i = (1 / (ln10 * cz_i)) * exp(-D_i / rc) * r_dot_n
    x_eta_i = (1.0 / (np.log(10) * df_sel['czgr'])) * np.exp(-D_i / RC_MPC) * r_dot_n
    W_eta = 1.0 / (sigma_eta**2)
    
    # Fit V0 in eta-space analytically
    V0_hat_eta = np.sum(W_eta * eta_obs * x_eta_i) / np.sum(W_eta * x_eta_i**2)
    
    # Chi-squared statistics
    chi2_null_eta = np.sum(W_eta * eta_obs**2)
    chi2_best_eta = np.sum(W_eta * (eta_obs - V0_hat_eta * x_eta_i)**2)
    delta_chi2_eta = chi2_null_eta - chi2_best_eta

    print(f"6dFGSv Dipole Amplitude (V0): {V0_hat_eta:.2f} km/s")
    print(f"6dFGSv Fit Improvement (Delta-chi^2): {delta_chi2_eta:.2f}")
    print("-" * 60)

# ==========================================
# Main Execution Block
# ==========================================
if __name__ == "__main__":
    analyze_cf4("data/cf4_groups.csv")
    analyze_6dfgsv("data/6dfgsv.csv")