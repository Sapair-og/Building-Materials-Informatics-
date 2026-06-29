import os
import pickle
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.gaussian_process import GaussianProcessRegressor

app = FastAPI(
    title="OptiFormulate API",
    description="Materials Informatics REST API for nanoparticle composite property prediction and Bayesian active learning.",
    version="1.0.0"
)

# Global dictionary to store loaded model pipelines
models = {}

# Predefined categories for input validation
PARTICLE_TYPES = ["TiO2", "ZrO2", "ITO"]
LIGAND_TYPES = ["none", "silane-A", "silane-B", "phosphonate"]
SOLVENT_SYSTEMS = ["PGMEA", "MEK", "water"]

class FormulationInput(BaseModel):
    particle_type: str = Field(..., description="Nanoparticle core type: TiO2, ZrO2, or ITO")
    particle_loading_wt: float = Field(..., alias="particle_loading_wt%", ge=5.0, le=45.0, description="Weight loading percentage of particles (5.0 - 45.0)")
    particle_size_nm: float = Field(..., ge=10.0, le=150.0, description="Core particle size in nm (10.0 - 150.0)")
    surface_ligand_type: str = Field(..., description="Ligand type: none, silane-A, silane-B, or phosphonate")
    dispersant_ratio: float = Field(..., ge=0.0, le=0.15, description="Dispersant-to-nanoparticle wt ratio (0.0 - 0.15)")
    solvent_system: str = Field(..., description="Solvent carrier: PGMEA, MEK, or water")
    cure_temp_C: float = Field(..., ge=80.0, le=200.0, description="Cure temperature in Celsius (80.0 - 200.0)")
    polymer_matrix_RI: float = Field(..., ge=1.48, le=1.55, description="Refractive index of the polymer matrix (1.48 - 1.55)")

    class Config:
        populate_by_name = True

class SuggestionQuery(BaseModel):
    objective: str = Field("Maximize Refractive Index", description="Optimization goal: Maximize Refractive Index, Minimize Haze, Maximize Dispersion Stability, Minimize CTE")
    min_stability: float = Field(70.0, ge=0.0, le=100.0, description="Minimum acceptable stability score constraint")
    max_haze: float = Field(10.0, ge=0.0, le=100.0, description="Maximum acceptable haze percentage constraint")
    exploration_factor: float = Field(1.96, ge=0.0, le=4.0, description="UCB exploration weight beta (higher = more exploration)")

@app.on_event("startup")
def load_models():
    global models
    targets = [
        'refractive_index', 'transmittance_%', 'haze_%',
        'dispersion_stability_score', 'composite_CTE'
    ]
    
    for target in targets:
        # Check for GPR model specifically (for uncertainty estimates)
        path = f'models/gpr_{target}_model.pkl'
        if os.path.exists(path):
            with open(path, 'rb') as f:
                models[target] = pickle.load(f)
        else:
            # Fallback to best model
            alt_path = f'models/best_{target}_model.pkl'
            if os.path.exists(alt_path):
                with open(alt_path, 'rb') as f:
                    models[target] = pickle.load(f)
                    
    if not models:
        print("Warning: No pickled models found in models/ directory. Run train_models.py first.")

@app.get("/")
def read_root():
    return {
        "status": "online",
        "loaded_models": list(models.keys()),
        "endpoints": ["/predict", "/recommend"]
    }

@app.post("/predict")
def predict_properties(payload: FormulationInput):
    if not models:
        raise HTTPException(status_code=503, detail="Models are not loaded on server.")
        
    # Input validation helper
    if payload.particle_type not in PARTICLE_TYPES:
        raise HTTPException(status_code=400, detail=f"Invalid particle_type. Must be one of {PARTICLE_TYPES}")
    if payload.surface_ligand_type not in LIGAND_TYPES:
        raise HTTPException(status_code=400, detail=f"Invalid surface_ligand_type. Must be one of {LIGAND_TYPES}")
    if payload.solvent_system not in SOLVENT_SYSTEMS:
        raise HTTPException(status_code=400, detail=f"Invalid solvent_system. Must be one of {SOLVENT_SYSTEMS}")

    # Map request payload to model features
    input_df = pd.DataFrame([{
        'particle_type': payload.particle_type,
        'particle_loading_wt%': payload.particle_loading_wt,
        'particle_size_nm': payload.particle_size_nm,
        'surface_ligand_type': payload.surface_ligand_type,
        'dispersant_ratio': payload.dispersant_ratio,
        'solvent_system': payload.solvent_system,
        'cure_temp_C': payload.cure_temp_C,
        'polymer_matrix_RI': payload.polymer_matrix_RI
    }])

    response = {}
    for prop, pipeline in models.items():
        preprocessor = pipeline.named_steps['preprocessor']
        regressor = pipeline.named_steps['regressor']
        
        # Transform features
        X_trans = preprocessor.transform(input_df)
        
        # Run prediction
        if isinstance(regressor, GaussianProcessRegressor):
            y_mean, y_std = regressor.predict(X_trans, return_std=True)
            response[prop] = {
                "value": float(y_mean[0]),
                "uncertainty_95_ci": float(y_std[0] * 1.96)
            }
        else:
            y_pred = regressor.predict(X_trans)
            response[prop] = {
                "value": float(y_pred[0]),
                "uncertainty_95_ci": None
            }
            
    return response

@app.post("/recommend")
def recommend_formulations(query: SuggestionQuery, polymer_matrix_ri: float = 1.50):
    if not models:
        raise HTTPException(status_code=503, detail="Models are not loaded on server.")

    # Screen 1,000 randomized formulations
    grid_size = 1000
    grid_pt = np.random.choice(PARTICLE_TYPES, size=grid_size)
    grid_load = np.random.uniform(5.0, 45.0, size=grid_size)
    grid_size_nm = np.random.uniform(10.0, 150.0, size=grid_size)
    grid_lig = np.random.choice(LIGAND_TYPES, size=grid_size)
    grid_disp = np.random.uniform(0.0, 0.15, size=grid_size)
    grid_solv = np.random.choice(SOLVENT_SYSTEMS, size=grid_size)
    grid_temp = np.random.uniform(80.0, 200.0, size=grid_size)
    grid_matrix = np.full(grid_size, polymer_matrix_ri)
    
    grid_df = pd.DataFrame({
        'particle_type': grid_pt,
        'particle_loading_wt%': grid_load,
        'particle_size_nm': grid_size_nm,
        'surface_ligand_type': grid_lig,
        'dispersant_ratio': grid_disp,
        'solvent_system': grid_solv,
        'cure_temp_C': grid_temp,
        'polymer_matrix_RI': grid_matrix
    })
    
    grid_preds = {}
    grid_uncs = {}
    
    for prop, pipeline in models.items():
        preprocessor = pipeline.named_steps['preprocessor']
        regressor = pipeline.named_steps['regressor']
        X_trans = preprocessor.transform(grid_df)
        
        if isinstance(regressor, GaussianProcessRegressor):
            y_mean, y_std = regressor.predict(X_trans, return_std=True)
            grid_preds[prop] = y_mean
            grid_uncs[prop] = y_std
        else:
            grid_preds[prop] = regressor.predict(X_trans)
            grid_uncs[prop] = np.zeros(grid_size)
            
    results_df = grid_df.copy()
    results_df['refractive_index'] = grid_preds['refractive_index']
    results_df['refractive_index_std'] = grid_uncs['refractive_index']
    results_df['haze_%'] = grid_preds['haze_%']
    results_df['haze_std'] = grid_uncs['haze_%']
    results_df['dispersion_stability_score'] = grid_preds['dispersion_stability_score']
    results_df['dispersion_stability_score_std'] = grid_uncs['dispersion_stability_score']
    results_df['composite_CTE'] = grid_preds['composite_CTE']
    results_df['composite_CTE_std'] = grid_uncs['composite_CTE']
    
    # Filter candidates by constraints
    valid_mask = (
        (results_df['dispersion_stability_score'] >= query.min_stability) &
        (results_df['haze_%'] <= query.max_haze)
    )
    valid_candidates = results_df[valid_mask].copy()
    
    if valid_candidates.empty:
        raise HTTPException(
            status_code=422, 
            detail="No candidate formulations satisfied the constraints. Try loosening the stability or haze criteria."
        )

    # Compute Acquisition Score (UCB / LCB)
    beta = query.exploration_factor
    if query.objective == "Maximize Refractive Index":
        valid_candidates['acquisition_score'] = valid_candidates['refractive_index'] + beta * valid_candidates['refractive_index_std']
        sorted_candidates = valid_candidates.sort_values(by='acquisition_score', ascending=False)
    elif query.objective == "Minimize Haze":
        valid_candidates['acquisition_score'] = valid_candidates['haze_%'] - beta * valid_candidates['haze_std']
        sorted_candidates = valid_candidates.sort_values(by='acquisition_score', ascending=True)
    elif query.objective == "Maximize Dispersion Stability":
        valid_candidates['acquisition_score'] = valid_candidates['dispersion_stability_score'] + beta * valid_candidates['dispersion_stability_score_std']
        sorted_candidates = valid_candidates.sort_values(by='acquisition_score', ascending=False)
    else: # Minimize CTE
        valid_candidates['acquisition_score'] = valid_candidates['composite_CTE'] - beta * valid_candidates['composite_CTE_std']
        sorted_candidates = valid_candidates.sort_values(by='acquisition_score', ascending=True)

    # Return top 5 recommendations
    recommendations = sorted_candidates.head(5).to_dict(orient="records")
    return {
        "objective": query.objective,
        "constraints": {
            "min_stability": query.min_stability,
            "max_haze": query.max_haze
        },
        "recommendations": recommendations
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
