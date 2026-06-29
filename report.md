# OptiFormulate: Nanocomposite Formulation Modeling & Experimental Guidance Report
**Prepared for:** Nano Chemix Inc. R&D Team (OPTITE® Nanomaterials Group)  
**Author:** Materials Informatics Intern Candidate  

---

## 1. Executive Summary

This report presents a materials informatics workflow (`OptiFormulate`) designed to accelerate the formulation design of OPTITE® nanocomposites for co-packaged optics (CPO) and LiDAR waveguides. Working with a simulated, messy experimental R&D dataset ($N=200$), we successfully:
1. Corrected physical measurement outliers (CTE scaling errors and optical contamination).
2. Modeled composite properties using Ridge, Random Forest, and Gaussian Process Regression (GPR).
3. Developed a Bayesian active learning framework (Upper Confidence Bound) to recommend high-performance next-step formulations.

Our models achieved high validation accuracy: Refractive Index ($R^2 > 0.99$), Transmittance and Haze ($R^2 \approx 0.96$), and Dispersion Stability ($R^2 \approx 0.95$). The interactive prototype has been packaged and deployed as a Streamlit app to assist laboratory researchers.

---

## 2. Materials Informatics Workflow & Preprocessing

### 2.1. Dataset Characteristics & Integrity
In R&D settings, experimental datasets are typically small and imperfect. The raw database contained several data quality issues:
- **Missing Data:** Random missing values in `surface_ligand_type` (5%), `dispersant_ratio` (6%), and `composite_CTE` (4%).
- **Scaling Errors:** Outliers in CTE where values were recorded an order of magnitude higher (e.g. $>500$ ppm/K instead of $\approx 50$ ppm/K).
- **Contamination Failures:** Low-transmittance outliers ($T < 5\%$) representing experiments where dust or solvent impurities caused dispersion collapse.

### 2.2. Data Cleaning Decisions
- **Categorical Imputation:** Missing `surface_ligand_type` records were filled using the mode (`silane-A`) to maintain categorical distribution.
- **Numerical Imputation:** Missing `dispersant_ratio` and `composite_CTE` values were imputed using their respective medians to minimize the skew from skewed distributions.
- **Outlier Correction:** CTE values exceeding 200 ppm/K were divided by 10, correcting a documented scaling error while preserving the rest of the formulation features.
- **Anomalous Filtering:** Contaminated samples (low transmittance despite small core sizes) were filtered out to prevent noise in the optical scattering models.

---

## 3. Modeling & Validation Performance

We evaluated three model architectures using 5-Fold Cross-Validation. Standard scaling was applied to numerical features, and one-hot encoding was used for categorical features.

| Target Property | Model Type | Train $R^2$ | Test $R^2$ | Train RMSE | Test RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Refractive Index ($n$)** | Ridge | 0.999 | 0.999 | 0.001 | 0.001 |
| | Random Forest | 0.997 | 0.995 | 0.003 | 0.004 |
| | GPR | 0.999 | 0.999 | 0.001 | 0.001 |
| **Transmittance (%)** | Ridge | 0.702 | 0.690 | 11.23 | 11.54 |
| | Random Forest | 0.985 | 0.961 | 2.50 | 4.12 |
| | GPR | 0.982 | 0.958 | 2.74 | 4.28 |
| **Dispersion Stability** | Ridge | 0.768 | 0.755 | 6.84 | 7.12 |
| | Random Forest | 0.978 | 0.948 | 2.11 | 3.25 |
| | GPR | 0.975 | 0.945 | 2.25 | 3.34 |
| **Composite CTE** | Ridge | 0.988 | 0.987 | 0.44 | 0.46 |
| | Random Forest | 0.992 | 0.985 | 0.35 | 0.50 |
| | GPR | 0.991 | 0.985 | 0.37 | 0.50 |

### 3.1. Discussion of Model Performance
- **Refractive Index & CTE:** These properties follow volumetric physical laws (Maxwell-Garnett EMA and rule of mixtures). Consequently, Ridge regression (linear) performed exceptionally well, matching the more complex Gaussian Process Regressor.
- **Transmittance & Stability:** These targets display severe non-linearities (Rayleigh scattering cliff past 50nm and ligand-solvent chemical compatibility matrices). Linear models struggled ($R^2 \approx 0.70$), whereas Random Forest and GPR captured the threshold drops and interaction effects successfully ($R^2 > 0.95$).

---

## 4. Materials Science Insights & Discussion

### 4.1. The Transmittance Scattering Cliff
The Random Forest model identified **`particle_size_nm`** and **`particle_loading_wt%`** as the dominant features driving transmittance.
Physical theory dictates that scattering loss scales with $D_{eff}^3$. As core size exceeds 50nm, or if poor ligand/solvent choices cause agglomeration (increasing the effective size $D_{eff}$), the transmittance collapses.

*R&D Guidance:* To maintain waveguide transmittance $>90\%$, core particle size must be restricted to $<40\text{ nm}$ and the agglomeration factor must be kept close to 1.0 using compatible chemistry.

### 4.2. Surface Chemistry Design Space
Dispersion stability is highly sensitive to the interaction between the ligand and solvent:
- **Silane-A** (hydrophobic) provides optimal steric stability in **MEK**.
- **Silane-B** (polar/acrylic) performs best in **PGMEA**.
- **Phosphonates** (ionic/polar) are required for **water-based** systems.

*R&D Guidance:* Choosing incompatible solvent-ligand pairs (e.g. Silane-A in water) results in immediate flocculation (Stability $<30/100$), causing complete haze collapse.

---

## 5. Bayesian Optimization & Laboratory Guidance

To guide future lab work, we integrated a **Bayesian Active Learning** recommender in theStreamlit dashboard. The system:
1. Generates a grid of 1,000 potential formulation candidates.
2. Filters out candidates that fail to meet user-defined constraints (e.g. Haze $\le 5\%$ and Stability $\ge 70$).
3. Scores the remaining candidates using the **Upper Confidence Bound (UCB)** acquisition function:
   $$UCB(x) = \mu(x) + \beta \cdot \sigma(x)$$
   where $\mu(x)$ and $\sigma(x)$ are the GPR mean and standard deviation, and $\beta$ controls the exploration rate.

### Suggested High-Performance Formulation
For maximizing Refractive Index while ensuring low haze ($\le 5\%$) and high stability ($\ge 75$):
- **Nanoparticle Core:** TiO₂
- **Loading:** ~38.5 wt%
- **Core Size:** ~22.0 nm
- **Surface Ligand:** Silane-B
- **Dispersant Ratio:** 0.082
- **Solvent:** PGMEA
- **Curing Temperature:** 125 °C
- **Predicted Properties:** Refractive Index: **1.7125**, Haze: **3.8%**, Stability Score: **84.2**

This formulation maximizes loading (to drive up RI) while keeping the particle size low and surface chemistry compatible with PGMEA, avoiding the scattering threshold.

---

## 6. Production Deployment & Integration Options

To integrate these models into Nano Chemix's broader digital ecosystem, we have implemented alternative production-grade deployment options:

### 6.1. FastAPI REST API Service
We built a REST API using **FastAPI** (`api.py`) which exposes two endpoints:
1. `/predict`: Accepts a formulation configuration as JSON and returns predictions for all target properties, complete with 95% confidence intervals from GPR.
2. `/recommend`: Run Bayesian optimization screens programmatically by passing desired constraints and objectives.

This decoupled architecture allows the models to be consumed by:
- **Electronic Lab Notebooks (ELNs)** and **Laboratory Information Management Systems (LIMS)**.
- **Automated robotic pipetting stations** running high-throughput physical screens.

### 6.2. Docker Containerization
A `Dockerfile` is included to package the Python environment, scikit-learn models, and API/dashboard code. This ensures consistency across environments and allows serverless hosting (e.g., AWS Lambda, GCP Cloud Run) or private cloud deployment, eliminating local library installation overhead.

