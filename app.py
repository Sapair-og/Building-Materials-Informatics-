import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.gaussian_process import GaussianProcessRegressor

# Setup page config
st.set_page_config(
    page_title="OptiFormulate | Materials Informatics Dashboard",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling using CSS
st.markdown("""
<style>
    /* Main Layout Styling */
    .main {
        background-color: #f7f9fc;
    }
    
    /* Header styling */
    .main-title {
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 800;
        color: #1e293b;
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
        padding-bottom: 5px;
    }
    
    .subtitle {
        color: #64748b;
        font-size: 1.1rem;
        margin-top: 0px;
        margin-bottom: 30px;
    }
    
    /* Custom Card Design */
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
        border-left: 5px solid #3b82f6;
        margin-bottom: 20px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.05), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
    }
    .metric-title {
        font-size: 0.9rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 8px;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 4px;
    }
    .metric-uncertainty {
        font-size: 0.85rem;
        color: #ef4444;
        display: flex;
        align-items: center;
    }
    .metric-uncertainty.stable {
        color: #10b981;
    }
    
    /* Tabs Custom Styles */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 4px 4px 0px 0px;
        border: none;
        color: #64748b;
        font-size: 1.05rem;
        font-weight: 600;
    }
    .stTabs [data-baseweb="tab"]:focus {
        color: #1e3a8a;
    }
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        border-bottom: 3px solid #1e3a8a;
        color: #1e3a8a;
    }
    
    /* Section Headers */
    .section-header {
        font-size: 1.3rem;
        font-weight: 700;
        color: #1e3a8a;
        margin-top: 25px;
        margin-bottom: 15px;
        border-bottom: 1px solid #e2e8f0;
        padding-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load GPR models safely
@st.cache_resource
def load_models():
    models = {}
    targets = [
        'refractive_index', 'transmittance_%', 'haze_%',
        'dispersion_stability_score', 'composite_CTE'
    ]
    for target in targets:
        path = f'models/gpr_{target}_model.pkl'
        if os.path.exists(path):
            with open(path, 'rb') as f:
                models[target] = pickle.load(f)
        else:
            # Fallback to best model if GPR is not explicitly saved separately
            alt_path = f'models/best_{target}_model.pkl'
            if os.path.exists(alt_path):
                with open(alt_path, 'rb') as f:
                    models[target] = pickle.load(f)
    return models

models = load_models()

# App Header
st.markdown("<h1 class='main-title'>OptiFormulate</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Materials Informatics Prototype for Nanocomposite Formulations (OPTITE® R&D Support)</p>", unsafe_allow_html=True)

# Sidebar - Formulation Inputs
st.sidebar.markdown("### 🧪 Formulation Parameters")

particle_type = st.sidebar.selectbox(
    "Nanoparticle Core",
    ["TiO2", "ZrO2", "ITO"],
    index=0,
    help="TiO2: High RI, UV active. ZrO2: Moderate RI, high stability. ITO: Conductive / IR active."
)

polymer_matrix_ri = st.sidebar.slider(
    "Polymer Matrix RI (n_m)",
    min_value=1.48,
    max_value=1.55,
    value=1.50,
    step=0.01,
    help="Refractive index of the base polymer before nanoparticle loading."
)

particle_loading_wt = st.sidebar.slider(
    "Nanoparticle Loading (wt%)",
    min_value=5.0,
    max_value=45.0,
    value=20.0,
    step=0.5,
    help="Weight fraction of the nanoparticles in the composite formulation."
)

particle_size_nm = st.sidebar.slider(
    "Core Particle Size (nm)",
    min_value=10.0,
    max_value=150.0,
    value=35.0,
    step=1.0,
    help="Nominal core particle size before surface modification."
)

surface_ligand_type = st.sidebar.selectbox(
    "Surface Ligand Chemistry",
    ["none", "silane-A", "silane-B", "phosphonate"],
    index=1,
    help="Ligand chemical coupling agent. Controls dispersion compatibility and stability."
)

dispersant_ratio = st.sidebar.slider(
    "Dispersant Ratio (wt/wt)",
    min_value=0.0,
    max_value=0.15,
    value=0.07,
    step=0.01,
    help="Weight ratio of surfactant dispersant to nanoparticles."
)

solvent_system = st.sidebar.selectbox(
    "Solvent System",
    ["PGMEA", "MEK", "water"],
    index=0,
    help="Carrier solvent for dispersion state."
)

cure_temp_c = st.sidebar.slider(
    "Curing Temperature (°C)",
    min_value=80.0,
    max_value=200.0,
    value=130.0,
    step=5.0,
    help="Baking/curing temperature of composite film."
)

# App Content Tabs
tab_predictor, tab_suggester, tab_about = st.tabs([
    "🔮 Property Predictor & Uncertainty",
    "🎯 Next-Experiment Suggester (Bayesian Optimization)",
    "📖 Background & Methodology"
])

# --- TAB 1: PROPERTY PREDICTOR ---
with tab_predictor:
    st.markdown("<div class='section-header'>Composite Target Properties</div>", unsafe_allow_html=True)
    
    if not models:
        st.warning("⚠️ No trained models detected. Please run model training first.")
    else:
        # Construct current input DataFrame
        input_data = pd.DataFrame([{
            'particle_type': particle_type,
            'particle_loading_wt%': particle_loading_wt,
            'particle_size_nm': particle_size_nm,
            'surface_ligand_type': surface_ligand_type,
            'dispersant_ratio': dispersant_ratio,
            'solvent_system': solvent_system,
            'cure_temp_C': cure_temp_c,
            'polymer_matrix_RI': polymer_matrix_ri
        }])
        
        # Predict properties using GPR pipeline to get predictions + standard deviation (uncertainty)
        predictions = {}
        uncertainties = {}
        
        for prop, pipeline in models.items():
            preprocessor = pipeline.named_steps['preprocessor']
            regressor = pipeline.named_steps['regressor']
            
            # Transform features
            X_trans = preprocessor.transform(input_data)
            
            # Check if GPR or other model
            if isinstance(regressor, GaussianProcessRegressor):
                y_mean, y_std = regressor.predict(X_trans, return_std=True)
                predictions[prop] = y_mean[0]
                uncertainties[prop] = y_std[0]
            else:
                y_pred = regressor.predict(X_trans)
                predictions[prop] = y_pred[0]
                uncertainties[prop] = None  # No uncertainty for RF/Ridge
        
        # Display predictions in a grid of custom metric cards
        col1, col2, col3 = st.columns(3)
        col4, col5 = st.columns(2)
        
        with col1:
            ri = predictions.get('refractive_index', 0.0)
            ri_unc = uncertainties.get('refractive_index', 0.0)
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Refractive Index (n)</div>
                <div class="metric-value">{ri:.4f}</div>
                <div class="metric-uncertainty stable">± {ri_unc*1.96:.4f} (95% CI)</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col2:
            trans = predictions.get('transmittance_%', 0.0)
            trans_unc = uncertainties.get('transmittance_%', 0.0)
            status_class = "stable" if trans > 75 else "unstable"
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: {'#10b981' if trans > 75 else '#ef4444'}">
                <div class="metric-title">Transmittance (%)</div>
                <div class="metric-value">{trans:.2f}%</div>
                <div class="metric-uncertainty {status_class}">± {trans_unc*1.96:.2f}% (95% CI)</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col3:
            haze = predictions.get('haze_%', 0.0)
            haze_unc = uncertainties.get('haze_%', 0.0)
            status_class = "stable" if haze < 15 else "unstable"
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: {'#10b981' if haze < 15 else '#ef4444'}">
                <div class="metric-title">Haze (%)</div>
                <div class="metric-value">{haze:.2f}%</div>
                <div class="metric-uncertainty {status_class}">± {haze_unc*1.96:.2f}% (95% CI)</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col4:
            stab = predictions.get('dispersion_stability_score', 0.0)
            stab_unc = uncertainties.get('dispersion_stability_score', 0.0)
            status_class = "stable" if stab > 70 else "unstable"
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: {'#10b981' if stab > 70 else '#f59e0b'}">
                <div class="metric-title">Dispersion Stability Score</div>
                <div class="metric-value">{stab:.1f} / 100</div>
                <div class="metric-uncertainty {status_class}">± {stab_unc*1.96:.1f} (95% CI)</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col5:
            cte = predictions.get('composite_CTE', 0.0)
            cte_unc = uncertainties.get('composite_CTE', 0.0)
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #6366f1">
                <div class="metric-title">Composite CTE (ppm/K)</div>
                <div class="metric-value">{cte:.2f}</div>
                <div class="metric-uncertainty stable">± {cte_unc*1.96:.2f} (95% CI)</div>
            </div>
            """, unsafe_allow_html=True)

        # Domain warning flags
        st.markdown("<div class='section-header'>R&D Formulation Safety & Physical Flags</div>", unsafe_allow_html=True)
        
        # Check stability
        if predictions.get('dispersion_stability_score', 100) < 60:
            st.warning("⚠️ **Dispersion Stability Risk**: The stability score is critically low. This formulation has a high risk of rapid nanoparticle agglomeration and settling in the laboratory.")
        
        # Check transparency vs particle size
        if particle_size_nm > 50.0:
            st.info("ℹ️ **Scattering Notice**: Core size exceeds the Rayleigh threshold (50nm). Rayleigh/Mie scattering will likely result in increased haze and reduced transparency, which limits suitability for co-packaged optics (CPO) waveguides.")

        # Photocatalysis warning
        if particle_type == 'TiO2' and surface_ligand_type == 'none':
            st.error("🚨 **Photocatalytic Hazard**: Uncoated TiO2 nanoparticles exhibit high photocatalytic activity, which can degrade the surrounding polymer matrix under UV/visible light. A surface ligand (e.g. Silane-A) is highly recommended to passivate the surface.")

# --- TAB 2: ACTIVE LEARNING & DOES ---
with tab_suggester:
    st.markdown("<div class='section-header'>Bayesian Active Learning experiment Suggester</div>", unsafe_allow_html=True)
    st.markdown("""
    Researchers can use this tab to run a virtual screen and suggest the **next best experiment** to perform in the laboratory.
    The algorithm evaluates a grid of candidate formulation designs and ranks them using an acquisition function 
    (Upper Confidence Bound, UCB) that balances exploitation (targeting promising materials) and exploration (targeting high uncertainty regions).
    """)
    
    # User Optimization Target
    target_opt = st.selectbox(
        "Primary Design Objective",
        ["Maximize Refractive Index", "Minimize Haze", "Maximize Dispersion Stability", "Minimize CTE"]
    )
    
    # Constraints
    st.markdown("##### ⚙️ Physical Constraints")
    c_col1, c_col2 = st.columns(2)
    with c_col1:
        min_stability = st.slider("Minimum Stability Score Required", 0, 100, 70, step=5)
    with c_col2:
        max_haze = st.slider("Maximum Haze (%) Tolerated", 0, 100, 10, step=1)
        
    exploration_factor = st.slider(
        "Exploration vs. Exploitation (Beta)",
        min_value=0.0,
        max_value=4.0,
        value=1.96,
        step=0.1,
        help="Higher values favor exploring regions of high model uncertainty. Lower values focus on exploiting known optimal areas."
    )
    
    if st.button("🚀 Run Active Learning Suggestion Grid"):
        if not models:
            st.warning("⚠️ No trained models detected.")
        else:
            with st.spinner("Screening 1,000 candidate formulations..."):
                # Generate a random grid of 1,000 candidates
                grid_size = 1000
                grid_pt = np.random.choice(['TiO2', 'ZrO2', 'ITO'], size=grid_size)
                grid_load = np.random.uniform(5.0, 45.0, size=grid_size)
                grid_size_nm = np.random.uniform(10.0, 150.0, size=grid_size)
                grid_lig = np.random.choice(['none', 'silane-A', 'silane-B', 'phosphonate'], size=grid_size)
                grid_disp = np.random.uniform(0.0, 0.15, size=grid_size)
                grid_solv = np.random.choice(['PGMEA', 'MEK', 'water'], size=grid_size)
                grid_temp = np.random.uniform(80.0, 200.0, size=grid_size)
                # Assume current matrix RI for consistency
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
                
                # Predict for all grid points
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
                
                # Combine results
                results_df = grid_df.copy()
                results_df['refractive_index'] = grid_preds['refractive_index']
                results_df['refractive_index_std'] = grid_uncs['refractive_index']
                results_df['transmittance_%'] = grid_preds['transmittance_%']
                results_df['haze_%'] = grid_preds['haze_%']
                results_df['haze_std'] = grid_uncs['haze_%']
                results_df['dispersion_stability_score'] = grid_preds['dispersion_stability_score']
                results_df['dispersion_stability_score_std'] = grid_uncs['dispersion_stability_score']
                results_df['composite_CTE'] = grid_preds['composite_CTE']
                results_df['composite_CTE_std'] = grid_uncs['composite_CTE']
                
                # Filter by constraints
                # Make sure candidates satisfy minimum stability and maximum haze
                valid_mask = (
                    (results_df['dispersion_stability_score'] >= min_stability) &
                    (results_df['haze_%'] <= max_haze)
                )
                
                valid_candidates = results_df[valid_mask].copy()
                
                if valid_candidates.empty:
                    st.error("❌ No candidate formulations satisfied the constraints. Try loosening the stability or haze constraints.")
                else:
                    # Apply Acquisition Function (UCB/LCB)
                    if target_opt == "Maximize Refractive Index":
                        # UCB = Mean + Beta * Std
                        valid_candidates['Acquisition_Score'] = (
                            valid_candidates['refractive_index'] + 
                            exploration_factor * valid_candidates['refractive_index_std']
                        )
                        sorted_candidates = valid_candidates.sort_values(by='Acquisition_Score', ascending=False)
                        
                    elif target_opt == "Minimize Haze":
                        # LCB = Mean - Beta * Std
                        valid_candidates['Acquisition_Score'] = (
                            valid_candidates['haze_%'] - 
                            exploration_factor * valid_candidates['haze_std']
                        )
                        sorted_candidates = valid_candidates.sort_values(by='Acquisition_Score', ascending=True)
                        
                    elif target_opt == "Maximize Dispersion Stability":
                        valid_candidates['Acquisition_Score'] = (
                            valid_candidates['dispersion_stability_score'] + 
                            exploration_factor * valid_candidates['dispersion_stability_score_std']
                        )
                        sorted_candidates = valid_candidates.sort_values(by='Acquisition_Score', ascending=False)
                        
                    else: # Minimize CTE
                        valid_candidates['Acquisition_Score'] = (
                            valid_candidates['composite_CTE'] - 
                            exploration_factor * valid_candidates['composite_CTE_std']
                        )
                        sorted_candidates = valid_candidates.sort_values(by='Acquisition_Score', ascending=True)
                    
                    # Display top 5 recommendations
                    st.success(f"Successfully screened. Showing top 5 recommended experiments for '{target_opt}':")
                    
                    display_cols = [
                        'particle_type', 'particle_loading_wt%', 'particle_size_nm',
                        'surface_ligand_type', 'dispersant_ratio', 'solvent_system', 'cure_temp_C',
                        'refractive_index', 'haze_%', 'dispersion_stability_score', 'composite_CTE'
                    ]
                    
                    formatted_df = sorted_candidates[display_cols].head(5).copy()
                    
                    # Formatting numbers
                    formatted_df['particle_loading_wt%'] = formatted_df['particle_loading_wt%'].map('{:.1f}%'.format)
                    formatted_df['particle_size_nm'] = formatted_df['particle_size_nm'].map('{:.1f} nm'.format)
                    formatted_df['dispersant_ratio'] = formatted_df['dispersant_ratio'].map('{:.3f}'.format)
                    formatted_df['cure_temp_C'] = formatted_df['cure_temp_C'].map('{:.1f} °C'.format)
                    formatted_df['refractive_index'] = formatted_df['refractive_index'].map('{:.4f}'.format)
                    formatted_df['haze_%'] = formatted_df['haze_%'].map('{:.2f}%'.format)
                    formatted_df['dispersion_stability_score'] = formatted_df['dispersion_stability_score'].map('{:.1f}'.format)
                    formatted_df['composite_CTE'] = formatted_df['composite_CTE'].map('{:.2f}'.format)
                    
                    st.dataframe(formatted_df, use_container_width=True)
                    
                    # Scientific advice
                    best_rec = sorted_candidates.iloc[0]
                    st.info(f"💡 **Recommended Next Formulation**: Run an experiment with **{best_rec['particle_type']}** nanoparticles, loaded at **{best_rec['particle_loading_wt%']:.1f} wt%** (size **{best_rec['particle_size_nm']:.1f} nm**), functionalized with **{best_rec['surface_ligand_type']}** ligand in **{best_rec['solvent_system']}** solvent at a dispersant ratio of **{best_rec['dispersant_ratio']:.3f}**, cured at **{best_rec['cure_temp_C']:.1f}°C**. This is expected to yield: **RI: {best_rec['refractive_index']:.4f}**, **Haze: {best_rec['haze_%']:.2f}%**, **Stability: {best_rec['dispersion_stability_score']:.1f}/100**.")

# --- TAB 3: ABOUT & METHODOLOGY ---
with tab_about:
    st.markdown("<div class='section-header'>Domain Context & Physics Rules</div>", unsafe_allow_html=True)
    st.markdown(r"""
    This materials informatics prototype is tailored for **Nano Chemix Inc.** to support the R&D of **OPTITE®** nanocomposites, which are targeting optical interconnects, co-packaged optics (CPO), and LiDAR devices.
    
    ### Physical Models Behind the System
    1. **Maxwell-Garnett Effective Medium Approximation (EMA)**
       Refractive index ($n$) of the composite is calculated from the volume fractions ($\phi$) and dielectric constants ($\epsilon = n^2$) of the polymer matrix ($m$) and nanoparticle core ($p$):
       
       $$\epsilon_{eff} = \epsilon_m \left( 1 + \frac{3\phi(\epsilon_p - \epsilon_m)/(\epsilon_p + 2\epsilon_m)}{1 - \phi(\epsilon_p - \epsilon_m)/(\epsilon_p + 2\epsilon_m)} \right)$$
       
       $$n_{eff} = \sqrt{\epsilon_{eff}}$$
       
    2. **Rayleigh-Gans Light Scattering & Transparency**
       To maintain high transparency and low haze in visible light ($\lambda \approx 550nm$), nanoparticles must remain dispersed below the scattering threshold ($D < \lambda/10 \approx 50nm$). Agglomeration (measured via the Agglomeration Factor, $AF$, based on surface ligand and solvent compatibility) scales the nominal particle size to an effective size $D_{eff} = D_{base} \times AF$. The scattering coefficient scales as:
       
       $$\alpha_s \propto \phi \cdot D_{eff}^3 \cdot (n_p - n_m)^2$$
       
       This causes transmittance to drop off sharply according to the Beer-Lambert law ($T = 100 \cdot e^{-\alpha_s t}$).
       
    3. **Dispersion Stability**
       Nanoparticles are thermodynamically prone to agglomerating and settling. Surface chemical ligands (e.g. silane coupling agents) reduce the surface tension and provide steric/electrostatic stabilization. Stability is predicted from the chemical compatibility between the surface ligand and the solvent system (e.g. hydrophobic silanes perform best in MEK, while polar phosphonates require water).
       
    4. **Coefficient of Thermal Expansion (CTE)**
       Incorporating low-CTE nanoparticles restricts polymer matrix chain mobility, decreasing the composite's overall thermal expansion rate. This is modeled using the rule of mixtures combined with a mobility-restriction bow term:
       
       $$CTE_{composite} = (1 - \phi)CTE_m + \phi CTE_p - 20\phi(1-\phi)$$
       
    ### Machine Learning Workflow
    - **Dataset**: A messy, small-sample lab notebook simulation containing $N=200$ records with missing values (e.g., in dispersant ratio, surface ligand, and CTE) and experimental outliers (contamination and scaling errors).
    - **Models**: Compared Linear/Ridge regression, Random Forest, and Gaussian Process Regression (GPR).
    - **GPR and Bayesian Optimization**: GPR with a Matern kernel fits the non-linear composite responses and provides prediction variance ($\sigma$), which is directly utilized in our Expected Improvement / UCB grid search to guide the recommendation loop.
    """)
