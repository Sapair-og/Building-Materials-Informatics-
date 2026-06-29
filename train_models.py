import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.metrics import mean_squared_error, r2_score

# Create models directory
os.makedirs('models', exist_ok=True)

# Load clean dataset
print("Loading cleaned dataset...")
df = pd.read_csv('data/cleaned_formulations.csv')

# Define features and targets
features = [
    'particle_type', 'particle_loading_wt%', 'particle_size_nm',
    'surface_ligand_type', 'dispersant_ratio', 'solvent_system',
    'cure_temp_C', 'polymer_matrix_RI'
]

targets = [
    'refractive_index', 'transmittance_%', 'haze_%',
    'dispersion_stability_score', 'composite_CTE'
]

# Set up preprocessing pipeline
categorical_features = ['particle_type', 'surface_ligand_type', 'solvent_system']
numeric_features = [
    'particle_loading_wt%', 'particle_size_nm', 'dispersant_ratio',
    'cure_temp_C', 'polymer_matrix_RI'
]

# Preprocessor converts categoricals to one-hot and scales numeric features
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ]
)

# K-Fold Cross Validation setting
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Models to compare
def get_gpr_model():
    # Kernel combination: Constant * Matern (for smooth non-linear relationships) + WhiteKernel (noise)
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, length_scale_bounds=(1e-2, 1e2), nu=1.5) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1e1))
    return GaussianProcessRegressor(kernel=kernel, alpha=0.0, n_restarts_optimizer=10, random_state=42)

models = {
    'Ridge': Ridge(alpha=1.0),
    'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42, max_depth=8),
    'GPR': get_gpr_model()
}

results_summary = {}

for target in targets:
    print(f"\n=========================================")
    print(f"Modeling Target: {target}")
    print(f"=========================================")
    
    X = df[features]
    y = df[target]
    
    results_summary[target] = {}
    
    best_test_r2 = -float('inf')
    best_model_name = None
    best_pipeline = None
    gpr_pipeline = None
    
    for model_name, model in models.items():
        # Create pipeline: Preprocessing -> Regressor
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', model)
        ])
        
        # Run Cross-Validation
        cv_results = cross_validate(
            pipeline, X, y, cv=kf,
            scoring=('r2', 'neg_root_mean_squared_error'),
            return_train_score=True
        )
        
        train_r2 = np.mean(cv_results['train_r2'])
        test_r2 = np.mean(cv_results['test_r2'])
        train_rmse = -np.mean(cv_results['train_neg_root_mean_squared_error'])
        test_rmse = -np.mean(cv_results['test_neg_root_mean_squared_error'])
        
        print(f"Model: {model_name:12} | Train R²: {train_r2:6.3f} | Test R²: {test_r2:6.3f} | Train RMSE: {train_rmse:6.3f} | Test RMSE: {test_rmse:6.3f}")
        
        results_summary[target][model_name] = {
            'train_r2': train_r2,
            'test_r2': test_r2,
            'train_rmse': train_rmse,
            'test_rmse': test_rmse
        }
        
        # Track the best model based on CV Test R2
        if test_r2 > best_test_r2:
            best_test_r2 = test_r2
            best_model_name = model_name
            best_pipeline = pipeline
            
        if model_name == 'GPR':
            gpr_pipeline = pipeline
            
    # Train best model on full dataset and save it
    print(f"\nFitting best model ({best_model_name}) on full dataset...")
    best_pipeline.fit(X, y)
    with open(f'models/best_{target}_model.pkl', 'wb') as f:
        pickle.dump(best_pipeline, f)
        
    # Fit and save GPR model specifically (for active learning uncertainty predictions)
    if best_model_name != 'GPR' and gpr_pipeline is not None:
        print(f"Fitting GPR model on full dataset for uncertainty estimates...")
        gpr_pipeline.fit(X, y)
        with open(f'models/gpr_{target}_model.pkl', 'wb') as f:
            pickle.dump(gpr_pipeline, f)
            
    # Extract Feature Importances from Random Forest
    rf_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, max_depth=8))
    ])
    rf_pipeline.fit(X, y)
    
    # Get feature names after preprocessing
    cat_encoder = rf_pipeline.named_steps['preprocessor'].named_transformers_['cat']
    cat_feature_names = cat_encoder.get_feature_names_out(categorical_features).tolist()
    all_feature_names = numeric_features + cat_feature_names
    
    importances = rf_pipeline.named_steps['regressor'].feature_importances_
    
    # Sort feature importances
    sorted_idx = np.argsort(importances)[::-1]
    
    print("\nRandom Forest Top Features:")
    for idx in sorted_idx[:5]:
        print(f" - {all_feature_names[idx]:30}: {importances[idx]:.4f}")

# Write results summary to text file for reference in report/README
with open('models/modeling_results.txt', 'w') as f:
    f.write("OptiFormulate - ML Modeling Validation Performance (5-Fold CV)\n")
    f.write("=================================================================\n\n")
    for target, models_data in results_summary.items():
        f.write(f"Target Property: {target}\n")
        f.write("-" * 40 + "\n")
        for model_name, metrics in models_data.items():
            f.write(f"  Model: {model_name}\n")
            f.write(f"    Train R2: {metrics['train_r2']:.4f} | Test R2: {metrics['test_r2']:.4f}\n")
            f.write(f"    Train RMSE: {metrics['train_rmse']:.4f} | Test RMSE: {metrics['test_rmse']:.4f}\n")
        f.write("\n")

print("\nModeling workflow completed. All models and results log saved successfully.")
