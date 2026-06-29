# OptiFormulate: Materials Informatics for OPTITE® Nanomaterials

OptiFormulate is a materials informatics prototype designed for **Nano Chemix Inc.** to guide nanoparticle-polymer formulation design for next-generation **OPTITE®** optical nanocomposites. 

In optical interconnects, co-packaged optics (CPO), and LiDAR devices, materials must achieve high refractive indices ($n$) while maintaining near-perfect transmittance ($T$) and long-term chemical dispersion stability. This project implements the end-to-end data lifecycle: generating physics-informed synthetic lab records, executing exploratory data analysis (EDA), training machine learning algorithms (including Gaussian Process Regression), and deploying an interactive dashboard with a Bayesian active learning experiment recommender.

---

## 🧪 Materials Science & Physics Principles

Unlike generic machine learning projects, OptiFormulate's synthetic dataset is generated using physical models of composite media:
1. **Refractive Index mixing (Maxwell-Garnett EMA):** Predicts composite permittivity from nanoparticle volume fractions and core/matrix refractive indices:
   $$\epsilon_{eff} = \epsilon_m \left( 1 + \frac{3\phi(\epsilon_p - \epsilon_m)/(\epsilon_p + 2\epsilon_m)}{1 - \phi(\epsilon_p - \epsilon_m)/(\epsilon_p + 2\epsilon_m)} \right)$$
2. **Rayleigh-Gans Light Scattering:** Haze and transmittance loss are computed based on the Rayleigh threshold ($\approx \lambda/10$, or 50nm for visible light). Surface ligand and solvent incompatibilities increase the *agglomeration factor*, driving effective size and causing sharp transmittance collapse.
3. **Steric Dispersion Stability:** Bounded score modeling ligand-solvent compatibility (e.g. hydrophobic silanes in MEK vs. polar phosphonates in water).
4. **Thermal Expansion restriction:** Rule-of-mixtures CTE decay with matrix chain restriction:
   $$CTE_{composite} = (1 - \phi)CTE_m + \phi CTE_p - 20\phi(1-\phi)$$

---

## 📁 Repository Structure

```
/OptiFormulate
│   generate_dataset.py     # Physics-informed synthetic dataset generator
│   eda.py                  # Data cleaning, imputation, outlier treatment, and plots
│   train_models.py         # Cross-validation, GPR/RF/Ridge modeling, and pickling
│   app.py                  # Interactive Streamlit predictor and active learning tool
│   requirements.txt        # Package dependencies
│   README.md               # Project documentation (this file)
│   report.md               # Technical analysis report
├───data
│       synthetic_formulations.csv   # Raw, messy generated lab records
│       cleaned_formulations.csv     # Cleaned and processed dataset
├───models
│       best_*.pkl                   # Best models for each target property
│       gpr_*.pkl                    # Gaussian Process models for uncertainty predictions
│       modeling_results.txt         # Metric output from validation runs
└───notebooks
    └───plots
            *.png                    # Visualizations (correlation, RI, size, stability)
```

---

## ⚙️ Quick Start & Usage

### 1. Set Up Environment
Create and activate a virtual environment, then install dependencies:
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# Install packages
pip install -r requirements.txt
```

### 2. Generate the Dataset
Create the physics-informed messy experimental database ($N = 200$):
```bash
python generate_dataset.py
```

### 3. Run Data Cleaning & EDA
Process missing values, resolve CTE scaling errors, clean contamination, and generate analysis plots:
```bash
python eda.py
```

### 4. Train Models
Validate Ridge, Random Forest, and Gaussian Process models using 5-Fold Cross-Validation:
```bash
python train_models.py
```

### 5. Launch the Model Interface

#### Option A: Streamlit Interactive UI (Frontend App)
Deploy the local web app dashboard to test predictors and Bayesian recommendations interactively:
```bash
streamlit run app.py
```

#### Option B: FastAPI REST API (Backend Service)
Deploy a high-performance REST API backend to serve predictions and active learning recommendation queries as JSON:
```bash
python api.py
```
You can access the interactive API docs at `http://localhost:8000/docs`.

---

## 🐳 Containerized Deployment (Docker)

To deploy the prototype onto cloud container services (e.g. AWS ECS, GCP Cloud Run, or Render), build and run the Docker container:

```bash
# Build the Docker image
docker build -t optiformulate:latest .

# Run the container (maps the FastAPI port)
docker run -p 8000:8000 optiformulate:latest

# Or run the container mapping the Streamlit port (override command)
docker run -p 8501:8501 optiformulate:latest streamlit run app.py --server.port=8501 --server.address=0.0.0.0
```

---

## 📊 Summary of Modeling Validation Performance
The models were validated using 5-Fold Cross-Validation. A summary of performance is outputted to `models/modeling_results.txt` upon running the training script.

Key takeaways:
- **Refractive Index ($n$):** Excellent predictive performance ($R^2 > 0.99$, RMSE $< 0.003$) using Ridge and GPR, reflecting the deterministic volumetric relation of Maxwell-Garnett EMA.
- **Transmittance & Haze:** Highly non-linear step-function behavior. Random Forest and GPR capture the Rayleigh-Gans threshold collapse accurately, yielding $R^2 \approx 0.96$.
- **Stability Score:** Heavily dependent on discrete surface chemistry compatibility. Random Forest and GPR successfully map solvent-ligand interactions ($R^2 \approx 0.95$).

---

## ⚠️ Limitations & Real-world Trade-offs
- **Synthetic Simplification:** While physics-informed, synthetic data cannot capture complex chemical synergistic degradation (e.g. cross-linking limits, oxidation, or multi-ligand steric interactions).
- **Physical Assumptions:** Film thickness is assumed constant at 10 $\mu m$ and wavelengths are fixed to 550nm. Real optical interconnects experience chromatic dispersion.
- **Small-N Overfitting:** Real lab trials are scarce. In actual implementation, transfer learning from bulk databases or high-throughput DFT simulations is utilized to warm-start models.
