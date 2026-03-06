"""
03_statistical_validation.py

Step 3 of the V3 Cosmic Trace Project analysis pipeline.
This script performs rigorous Monte-Carlo and bootstrap validations to assess 
the robustness of the CF4 velocity dipole signal against survey geometry, 
look-elsewhere effects, and sampling variance.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# ==========================================
# 1. Constants & Pre-Registered Parameters
# ==========================================
PANTHEON_L = 270.0      # degrees
PANTHEON_B = 30.0       # degrees
RC_MPC = 240.0          # Mpc
H0 = 70.0               # km/s/Mpc
C_KM_S = 299792.458     # Speed of light in km/s
SIGMA_STAR = 250.0      # km/s

# Fixed Random Seed for exact reproducibility
RNG_SEED = 42

def sph2cart(l_deg, b_deg):
    """Convert Galactic coordinates to Cartesian unit vector."""
    l_rad = np.radians(l_deg)
    b_rad = np.radians(b_deg)
    return np.array([
        np.cos(b_rad) * np.cos(l_rad),
        np.cos(b_rad) * np.sin(l_rad),
        np.sin(b_rad)
    ])

N_HAT_REF = sph2cart(PANTHEON_L, PANTHEON_B)

def folded_angle(v1, v2):
    """Calculate the folded angle between two vectors, handling sign degeneracy."""
    dot_prod = np.clip(np.dot(v1, v2), -1.0, 1.0)
    theta_deg = np.degrees(np.arccos(dot_prod))
    return min(theta_deg, 180.0 - theta_deg)

# ==========================================
# 2. Base Fitting Functions
# ==========================================
def compute_delta_chi2(v_i, W, r_hats, dists, axis_vector):
    """Calculate fit improvement (Delta-chi^2) for a given axis."""
    r_dot_n = np.dot(r_hats, axis_vector)
    x_i = np.exp(-dists / RC_MPC) * r_dot_n
    
    chi2_null = np.sum(W * v_i**2)
    
    denominator = np.sum(W * x_i**2)
    if denominator == 0:
        return 0.0
        
    V0_hat = np.sum(W * v_i * x_i) / denominator
    chi2_best = np.sum(W * (v_i - V0_hat * x_i)**2)
    
    return chi2_null - chi2_best

def optimize_free_axis(v_i, W, r_hats, dists):
    """Find the best-fit dipole axis that maximizes Delta-chi^2."""
    def objective(params):
        l_deg, b_deg = params
        axis = sph2cart(l_deg, b_deg)
        # Minimize -Delta_chi2
        return -compute_delta_chi2(v_i, W, r_hats, dists, axis)
        
    # Initial guess: Pantheon axis
    res = minimize(objective, x0=[PANTHEON_L, PANTHEON_B], method='Nelder-Mead')
    best_l, best_b = res.x
    best_axis = sph2cart(best_l, best_b)
    return best_axis

# ==========================================
# 3. Data Loading
# ==========================================
def load_cf4_data(filepath="data/cf4_groups.csv"):
    df = pd.read_csv(filepath)
    z_cmb = df['Vcmb'] / C_KM_S
    df_sel = df[(z_cmb > 0) & (z_cmb < 0.05)].copy()
    
    v_i = df_sel['Vpec'].values
    dists = df_sel['Dist'].values
    
    sigma_v_dm = (np.log(10) / 5.0) * H0 * dists * df_sel['e_DMav'].values
    sigma_v_total = np.sqrt(SIGMA_STAR**2 + sigma_v_dm**2)
    W = 1.0 / (sigma_v_total**2)
    
    coords = np.column_stack([df_sel['GLON'].values, df_sel['GLAT'].values])
    r_hats = np.array([sph2cart(l, b) for l, b in coords])
    
    return v_i, W, r_hats, dists, coords

# ==========================================
# 4. Validation Modules
# ==========================================
def run_sky_shuffle(v_i, W, dists, coords, obs_delta_chi2, n_iter=1000):
    print(f"\n--- 1. Sky-Shuffle Permutation Test (N={n_iter}) ---")
    rng = np.random.default_rng(seed=RNG_SEED)
    dchi2_perm = np.zeros(n_iter)
    
    for k in range(n_iter):
        shuffled_idx = rng.permutation(len(v_i))
        shuffled_coords = coords[shuffled_idx]
        shuffled_r_hats = np.array([sph2cart(l, b) for l, b in shuffled_coords])
        
        dchi2_perm[k] = compute_delta_chi2(v_i, W, shuffled_r_hats, dists, N_HAT_REF)
        
    p_emp = (1.0 + np.sum(dchi2_perm >= obs_delta_chi2)) / (n_iter + 1.0)
    
    print(f"Observed Delta-chi^2 : {obs_delta_chi2:.2f}")
    print(f"Null Median          : {np.median(dchi2_perm):.2f}")
    print(f"Null Max             : {np.max(dchi2_perm):.2f}")
    print(f"Empirical p-value    : {p_emp:.4f}")

def run_random_axis_ensemble(v_i, W, r_hats, dists, obs_delta_chi2, n_iter=2000):
    print(f"\n--- 2. Random-Axis Ensemble Test (N={n_iter}) ---")
    rng = np.random.default_rng(seed=RNG_SEED)
    dchi2_rand = np.zeros(n_iter)
    
    for k in range(n_iter):
        # Isotropic random axis on a sphere
        z = rng.uniform(-1, 1)
        phi = rng.uniform(0, 2 * np.pi)
        x = np.sqrt(1 - z**2) * np.cos(phi)
        y = np.sqrt(1 - z**2) * np.sin(phi)
        rand_axis = np.array([x, y, z])
        
        dchi2_rand[k] = compute_delta_chi2(v_i, W, r_hats, dists, rand_axis)
        
    percentile = np.mean(dchi2_rand < obs_delta_chi2) * 100
    print(f"Pantheon Axis Percentile Rank: {percentile:.1f}th percentile")

def run_bootstrap_stability(v_i, W, r_hats, dists, n_iter=200):
    print(f"\n--- 3. Bootstrap Axis Stability Test (N={n_iter}) ---")
    rng = np.random.default_rng(seed=RNG_SEED)
    theta_fold_list = np.zeros(n_iter)
    n_samples = len(v_i)
    
    for k in range(n_iter):
        boot_idx = rng.choice(n_samples, n_samples, replace=True)
        v_boot = v_i[boot_idx]
        W_boot = W[boot_idx]
        r_hats_boot = r_hats[boot_idx]
        dists_boot = dists[boot_idx]
        
        free_axis_boot = optimize_free_axis(v_boot, W_boot, r_hats_boot, dists_boot)
        theta_fold_list[k] = folded_angle(free_axis_boot, N_HAT_REF)
        
    median_theta = np.median(theta_fold_list)
    p16 = np.percentile(theta_fold_list, 16)
    p84 = np.percentile(theta_fold_list, 84)
    
    print(f"Bootstrap Folded Angle Median: {median_theta:.1f} deg")
    print(f"16th - 84th Percentile Range : {p16:.1f} - {p84:.1f} deg")

# ==========================================
# Main Execution Block
# ==========================================
if __name__ == "__main__":
    try:
        v_i, W, r_hats, dists, coords = load_cf4_data("data/cf4_groups.csv")
        obs_delta_chi2 = compute_delta_chi2(v_i, W, r_hats, dists, N_HAT_REF)
        
        run_sky_shuffle(v_i, W, dists, coords, obs_delta_chi2, n_iter=1000)
        run_random_axis_ensemble(v_i, W, r_hats, dists, obs_delta_chi2, n_iter=2000)
        run_bootstrap_stability(v_i, W, r_hats, dists, n_iter=200)
        
    except FileNotFoundError:
        print("Error: CF4 data not found. Please ensure data/cf4_groups.csv exists.")