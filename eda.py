import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style for high-quality plots
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16
})

# Create directory for plots
os.makedirs('notebooks/plots', exist_ok=True)

# Load raw dataset
print("Loading raw dataset...")
df = pd.read_csv('data/synthetic_formulations.csv')

# --- DATA CLEANING & IMPUTATION ---

print("\n--- Initial Missing Value Count ---")
print(df.isnull().sum())

# 1. Impute missing surface_ligand_type with the mode
mode_ligand = df['surface_ligand_type'].mode()[0]
df['surface_ligand_type'] = df['surface_ligand_type'].fillna(mode_ligand)
print(f"Imputed missing 'surface_ligand_type' with mode: '{mode_ligand}'")

# 2. Impute missing dispersant_ratio with the median
median_disp = df['dispersant_ratio'].median()
df['dispersant_ratio'] = df['dispersant_ratio'].fillna(median_disp)
print(f"Imputed missing 'dispersant_ratio' with median: {median_disp:.4f}")

# 3. Outlier Treatment for composite_CTE (scaling error where values were multiplied by 10)
# Normal CTE is in the range of 30-80 ppm/K. Outliers will be > 200 ppm/K.
cte_outlier_mask = df['composite_CTE'] > 200.0
num_cte_outliers = cte_outlier_mask.sum()
if num_cte_outliers > 0:
    print(f"Detected {num_cte_outliers} CTE scaling outliers. Correcting by dividing by 10...")
    df.loc[cte_outlier_mask, 'composite_CTE'] = df.loc[cte_outlier_mask, 'composite_CTE'] / 10.0

# 4. Impute missing composite_CTE with the median (after outlier correction)
median_cte = df['composite_CTE'].median()
df['composite_CTE'] = df['composite_CTE'].fillna(median_cte)
print(f"Imputed missing 'composite_CTE' with median: {median_cte:.2f}")

# 5. Outlier treatment for transmittance_% (contamination failures)
# Transmittance values that are extremely low (< 5%) when particle size is small (< 50nm) represent contamination.
# Let's find these anomalies and filter them out.
contamination_mask = (df['transmittance_%'] < 5.0) & (df['particle_size_nm'] < 50.0)
num_contaminations = contamination_mask.sum()
if num_contaminations > 0:
    print(f"Detected {num_contaminations} contaminated samples (transmittance < 5% with small particles). Removing from clean dataset...")
    df = df[~contamination_mask].reset_index(drop=True)

print("\n--- Cleaned Missing Value Count ---")
print(df.isnull().sum())

# Save cleaned dataset
df.to_csv('data/cleaned_formulations.csv', index=False)
print("Cleaned dataset saved at 'data/cleaned_formulations.csv'.")


# --- EXPLORATORY DATA ANALYSIS & VISUALIZATION ---

print("\nGenerating EDA plots...")

# Plot 1: Refractive Index vs. Particle Loading (wt%) by Particle Type
plt.figure(figsize=(8, 6))
sns.scatterplot(
    data=df,
    x='particle_loading_wt%',
    y='refractive_index',
    hue='particle_type',
    style='particle_type',
    palette='viridis',
    alpha=0.8,
    s=60
)
plt.title('Composite Refractive Index vs. Nanoparticle Loading')
plt.xlabel('Particle Loading (wt%)')
plt.ylabel('Refractive Index (n)')
plt.legend(title='Nanoparticle Type')
plt.tight_layout()
plt.savefig('notebooks/plots/refractive_index_vs_loading.png', dpi=300)
plt.close()

# Plot 2: Transmittance (%) vs. Particle Size (nm) with Rayleigh threshold indication
plt.figure(figsize=(8, 6))
sns.scatterplot(
    data=df,
    x='particle_size_nm',
    y='transmittance_%',
    hue='surface_ligand_type',
    palette='tab10',
    alpha=0.7,
    s=55
)
# Highlight the scattering threshold at ~50nm
plt.axvline(x=50, color='red', linestyle='--', alpha=0.5, label='Scattering Threshold (~λ/10)')
plt.title('Composite Transmittance vs. Nanoparticle Size')
plt.xlabel('Particle Size (nm)')
plt.ylabel('Transmittance (%)')
plt.legend(title='Ligand Type')
plt.tight_layout()
plt.savefig('notebooks/plots/transmittance_vs_size.png', dpi=300)
plt.close()

# Plot 3: Stability Score vs. Ligand Type (boxplot)
plt.figure(figsize=(8, 6))
sns.boxplot(
    data=df,
    x='surface_ligand_type',
    y='dispersion_stability_score',
    palette='pastel',
    hue='surface_ligand_type',
    legend=False
)
sns.stripplot(
    data=df,
    x='surface_ligand_type',
    y='dispersion_stability_score',
    color='black',
    alpha=0.3,
    size=4
)
plt.title('Dispersion Stability Score by Surface Ligand')
plt.xlabel('Surface Ligand Type')
plt.ylabel('Stability Score (0-100)')
plt.tight_layout()
plt.savefig('notebooks/plots/stability_vs_ligand.png', dpi=300)
plt.close()

# Plot 4: Correlation Heatmap of Numeric Variables
plt.figure(figsize=(8, 6))
numeric_cols = df.select_dtypes(include=[np.number]).columns
corr = df[numeric_cols].corr()
sns.heatmap(
    corr,
    annot=True,
    cmap='coolwarm',
    fmt='.2f',
    linewidths=0.5,
    vmin=-1,
    vmax=1
)
plt.title('Correlation Matrix of Formulation variables & Target Properties')
plt.tight_layout()
plt.savefig('notebooks/plots/correlation_matrix.png', dpi=300)
plt.close()

print("All EDA visualizations successfully saved in 'notebooks/plots/'.")
