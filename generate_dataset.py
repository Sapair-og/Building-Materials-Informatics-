import os
import numpy as np
import pandas as pd

# Set random seed for reproducibility
np.random.seed(42)

# Create data directory if it doesn't exist
os.makedirs('data', exist_ok=True)

# Generate 200 formulation records
n_samples = 200

# Input parameters
particle_types = np.random.choice(['TiO2', 'ZrO2', 'ITO'], size=n_samples, p=[0.4, 0.35, 0.25])
particle_loading_wt = np.random.uniform(5.0, 45.0, size=n_samples)  # 5% to 45% loading
particle_size_nm = np.random.uniform(10.0, 150.0, size=n_samples)    # 10 to 150 nm
surface_ligand_types = np.random.choice(['none', 'silane-A', 'silane-B', 'phosphonate'], size=n_samples, p=[0.2, 0.3, 0.3, 0.2])
dispersant_ratios = np.random.uniform(0.0, 0.15, size=n_samples)     # 0 to 0.15 ratio
solvent_systems = np.random.choice(['PGMEA', 'MEK', 'water'], size=n_samples, p=[0.4, 0.4, 0.2])
cure_temps = np.random.uniform(80.0, 200.0, size=n_samples)          # 80 to 200 C
polymer_matrix_ri = np.random.uniform(1.48, 1.55, size=n_samples)    # base RI of polymer matrix

# Create DataFrame
df = pd.DataFrame({
    'particle_type': particle_types,
    'particle_loading_wt%': particle_loading_wt,
    'particle_size_nm': particle_size_nm,
    'surface_ligand_type': surface_ligand_types,
    'dispersant_ratio': dispersant_ratios,
    'solvent_system': solvent_systems,
    'cure_temp_C': cure_temps,
    'polymer_matrix_RI': polymer_matrix_ri
})

# Define material physical properties
# densities in g/cm3
densities = {'TiO2': 4.23, 'ZrO2': 5.68, 'ITO': 7.12, 'polymer': 1.20}
# refractive indices at 550nm
ri_particles = {'TiO2': 2.55, 'ZrO2': 2.15, 'ITO': 1.95}
# CTE in ppm/K
cte_particles = {'TiO2': 9.0, 'ZrO2': 8.0, 'ITO': 8.0}
cte_matrix = 70.0

# Calculate target properties based on physical models
refractive_indices = []
transmittance_pcts = []
haze_pcts = []
stability_scores = []
composite_ctes = []

for i, row in df.iterrows():
    p_type = row['particle_type']
    wt = row['particle_loading_wt%'] / 100.0
    size = row['particle_size_nm']
    ligand = row['surface_ligand_type']
    disp_ratio = row['dispersant_ratio']
    solvent = row['solvent_system']
    temp = row['cure_temp_C']
    matrix_ri = row['polymer_matrix_RI']
    
    # 1. Convert weight fraction to volume fraction (phi)
    rho_p = densities[p_type]
    rho_m = densities['polymer']
    v_p = wt / rho_p
    v_m = (1.0 - wt) / rho_m
    phi = v_p / (v_p + v_m)
    
    # 2. Refractive Index via Maxwell-Garnett EMA
    n_p = ri_particles[p_type]
    n_m = matrix_ri
    epsilon_p = n_p ** 2
    epsilon_m = n_m ** 2
    
    # Maxwell-Garnett effective permittivity
    num = 3.0 * phi * (epsilon_p - epsilon_m) / (epsilon_p + 2.0 * epsilon_m)
    den = 1.0 - phi * (epsilon_p - epsilon_m) / (epsilon_p + 2.0 * epsilon_m)
    epsilon_eff = epsilon_m * (1.0 + num / den)
    n_eff = np.sqrt(epsilon_eff)
    
    # Add small measurement noise to RI
    n_eff_noisy = n_eff + np.random.normal(0, 0.005)
    refractive_indices.append(n_eff_noisy)
    
    # 3. Agglomeration Factor (AF) - how much the particles cluster together
    # Ligand-solvent compatibility penalty
    ligand_solvent_penalty = 0.0
    if ligand == 'none':
        ligand_solvent_penalty = 4.0
    elif ligand == 'silane-A':  # hydrophobic silane (likes MEK best, PGMEA ok, water bad)
        if solvent == 'MEK':
            ligand_solvent_penalty = 0.0
        elif solvent == 'PGMEA':
            ligand_solvent_penalty = 0.6
        else: # water
            ligand_solvent_penalty = 4.5
    elif ligand == 'silane-B':  # polar silane (likes PGMEA best, MEK ok, water bad)
        if solvent == 'PGMEA':
            ligand_solvent_penalty = 0.0
        elif solvent == 'MEK':
            ligand_solvent_penalty = 0.6
        else: # water
            ligand_solvent_penalty = 4.0
    elif ligand == 'phosphonate':  # polar/ionic (likes water best, others poor)
        if solvent == 'water':
            ligand_solvent_penalty = 0.0
        elif solvent == 'PGMEA':
            ligand_solvent_penalty = 3.0
        else: # MEK
            ligand_solvent_penalty = 4.0
            
    # Dispersant ratio penalty: optimal is around 0.06 - 0.09
    if disp_ratio < 0.07:
        disp_penalty = 3.0 * (1.0 - disp_ratio / 0.07)
    else:
        disp_penalty = 1.5 * (disp_ratio - 0.07) / 0.08
        
    # Temperature penalty: cure temp > 160 C increases agglomeration slightly due to thermal stability
    temp_penalty = 0.0
    if temp > 160.0:
        temp_penalty = 0.008 * (temp - 160.0)
        
    af = 1.0 + ligand_solvent_penalty + disp_penalty + temp_penalty
    
    # Effective size
    eff_size = size * af
    
    # 4. Transmittance and Haze via Rayleigh/Mie scattering model
    # Rayleigh-Gans scattering coefficient approximation:
    # alpha_s proportional to phi * D^3 * (n_p - n_m)^2 / lambda^4
    # let's assume lambda = 550nm, and normalize constants
    delta_n = n_p - n_m
    scattering_coeff = 1.2e-5 * phi * (eff_size ** 3) * (delta_n ** 2)
    
    # Film thickness of 10 microns assumed
    transmittance = 100.0 * np.exp(-scattering_coeff)
    # Clamp transmittance
    transmittance = max(0.0, min(100.0, transmittance))
    
    # Add noise to transmittance
    trans_noisy = transmittance + np.random.normal(0, 1.5)
    trans_noisy = max(0.0, min(100.0, trans_noisy))
    transmittance_pcts.append(trans_noisy)
    
    # Haze is inversely related to transmittance, with a max of 100%
    haze = 100.0 - transmittance
    haze_noisy = haze + np.random.normal(0, 1.5)
    haze_noisy = max(0.0, min(100.0, haze_noisy))
    haze_pcts.append(haze_noisy)
    
    # 5. Stability Score
    # Highly stable dispersions have low agglomeration (AF close to 1) and optimal dispersant
    stability = 100.0 - 18.0 * (af - 1.0)
    stability_noisy = stability + np.random.normal(0, 3.0)
    stability_noisy = max(0.0, min(100.0, stability_noisy))
    stability_scores.append(stability_noisy)
    
    # 6. CTE
    # Simple rule of mixtures with restriction term (nanoparticles restrict polymer expansion)
    cte_p = cte_particles[p_type]
    cte_comp = (1.0 - phi) * cte_matrix + phi * cte_p - 20.0 * phi * (1.0 - phi)
    cte_noisy = cte_comp + np.random.normal(0, 0.8)
    composite_ctes.append(cte_noisy)

df['refractive_index'] = refractive_indices
df['transmittance_%'] = transmittance_pcts
df['haze_%'] = haze_pcts
df['dispersion_stability_score'] = stability_scores
df['composite_CTE'] = composite_ctes

# --- INJECT IMPERFECTIONS (To match real lab data issues) ---

# 1. Missing Values (approx. 5% random missingness in select columns)
missing_indices_ligand = np.random.choice(n_samples, size=10, replace=False)
df.loc[missing_indices_ligand, 'surface_ligand_type'] = np.nan

missing_indices_dispersant = np.random.choice(n_samples, size=12, replace=False)
df.loc[missing_indices_dispersant, 'dispersant_ratio'] = np.nan

missing_indices_cte = np.random.choice(n_samples, size=8, replace=False)
df.loc[missing_indices_cte, 'composite_CTE'] = np.nan

# 2. Outliers (failed/corrupt experiments)
# Case A: 3 experiments where transmittance collapsed to zero due to contamination (outlier)
contamination_indices = np.random.choice(n_samples, size=3, replace=False)
df.loc[contamination_indices, 'transmittance_%'] = np.random.uniform(0.1, 2.0, size=3)
df.loc[contamination_indices, 'haze_%'] = np.random.uniform(95.0, 99.9, size=3)

# Case B: 2 measurement errors where CTE was written down scaled by 10 (e.g. 580 instead of 58)
cte_outlier_indices = np.random.choice(n_samples, size=2, replace=False)
df.loc[cte_outlier_indices, 'composite_CTE'] = df.loc[cte_outlier_indices, 'composite_CTE'] * 10.0

# Save to CSV
df.to_csv('data/synthetic_formulations.csv', index=False)
print("Synthetic dataset successfully generated at 'data/synthetic_formulations.csv'.")
