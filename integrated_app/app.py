import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
from integrated_app.utils import validate_smiles, get_molecule_info, draw_molecule_2d
from integrated_app.registry import PROPERTY_GROUPS, get_all_properties, get_adapter

st.set_page_config(page_title="Molecular AI Platform", layout="wide")

st.title("Molecular AI Platform")
st.subheader("Graph Neural Network Based Molecular Property Prediction")
st.markdown("---")

# STEP 1: MOLECULE INPUT
st.header("Step 1: Molecule Input")
smiles_input = st.text_input("Enter a SMILES string:", "CC(=O)OC1=CC=CC=C1C(=O)O")

validated_mol = None
canonical_smiles = None
if smiles_input:
    try:
        validated_mol, canonical_smiles = validate_smiles(smiles_input)
    except ValueError as e:
        st.error(str(e))

if validated_mol:
    col1, col2 = st.columns([1, 2])
    with col1:
        img = draw_molecule_2d(validated_mol)
        if img:
            st.image(img, caption="2D Molecular Structure")
    with col2:
        st.write("**Molecular Information:**")
        info = get_molecule_info(validated_mol)
        for k, v in info.items():
            st.write(f"- **{k}:** {v}")

st.markdown("---")

# STEP 2: PROPERTY SELECTION
st.header("Step 2: Property Selection")
st.write("What do you want to predict?")

# Format the selectbox with groups
formatted_options = []
for group, props in PROPERTY_GROUPS.items():
    formatted_options.append(f"--- {group} ---")
    for prop in props:
        formatted_options.append(prop)

selected_option = st.selectbox("Select Property ▼", formatted_options)
is_valid_property = selected_option and not selected_option.startswith("---")

# STEP 3: ADDITIONAL INPUTS
target_seq = ""
if is_valid_property and selected_option.startswith("BindingDB"):
    st.header("Step 3: Additional Inputs")
    st.info("The selected Drug-Target Interaction model requires the amino acid sequence of the target protein.")
    target_seq = st.text_area("Target / Protein (Amino Acid Sequence):", "")

st.markdown("---")

# STEP 4: PREDICT
if st.button("🔬 Predict", disabled=not (validated_mol and is_valid_property)):
    if selected_option.startswith("BindingDB") and not target_seq:
        st.error("Please enter a target protein sequence.")
    else:
        with st.spinner("Loading model and running prediction..."):
            try:
                adapter = get_adapter(selected_option)
                
                # Inference
                if selected_option.startswith("BindingDB"):
                    result = adapter.predict(canonical_smiles, target_seq)
                else:
                    result = adapter.predict(canonical_smiles)
                
                st.success("Prediction complete!")
                
                # RESULTS UI
                st.header("Results")
                if "ToxCast" in selected_option:
                    st.subheader("Predicted ToxCast Assay Activity")
                    st.write("The model predicts activity across ToxCast-related assays; this is not a universal human toxicity score.")
                    # result is a list of dicts: [{"Assay": name, "Probability": prob}, ...]
                    df = pd.DataFrame(result)
                    
                    st.write("**Top predicted assay activities:**")
                    st.dataframe(df.head(10), use_container_width=True)
                    
                    with st.expander("View all 617 assay predictions"):
                        st.dataframe(df, use_container_width=True)
                        
                    high_activity = sum(1 for r in result if r["Probability"] >= 0.8)
                    st.write(f"Number of highly predicted assay activities (>= 0.8): {high_activity}")
                    
                elif "Delaney" in selected_option:
                    st.subheader("Molecular Solubility Prediction")
                    st.metric(label="Predicted LogS", value=f"{result['logS']:.4f}")
                    st.metric(label="Estimated Solubility (mol/L)", value=f"{result['solubility_mol_L']:.4e}")
                    
                elif "BindingDB" in selected_option:
                    st.subheader("Drug-Target Interaction Prediction")
                    endpoint = selected_option.split("—")[1].strip()
                    st.write(f"**Drug:** {canonical_smiles}")
                    st.write(f"**Target Length:** {len(target_seq)} amino acids")
                    st.write(f"**Selected Endpoint:** {endpoint}")
                    
                    # result is dict: {'p_score': float, 'concentration': float, 'unit': str, 'affinity_tier': str}
                    st.metric(label=f"Predicted p{endpoint} (-log10 M)", value=f"{result['p_score']:.4f}")
                    st.metric(label="Concentration", value=f"{result['concentration']} {result['unit']}")
                    st.write(f"**Affinity Tier:** {result['affinity_tier']}")
                    
                elif "QM9" in selected_option:
                    st.subheader("QM9 Molecular Property Prediction")
                    st.metric(label="Predicted Dipole Moment", value=f"{result['Dipole Moment']:.6f} {result['Unit']}")

                st.markdown("---")
                
                # MODEL INFORMATION
                with st.expander("About this prediction"):
                    if "ToxCast" in selected_option:
                        st.write("- **Dataset:** ToxCast")
                        st.write("- **Model:** GINE")
                        st.write("- **Node features:** 19")
                        st.write("- **Edge features:** 14")
                        st.write("- **Output assays:** 617")
                    elif "Delaney" in selected_option:
                        st.write("- **Dataset:** ESOL (Delaney)")
                        st.write("- **Model:** GAT (Graph Attention Network)")
                        st.write("- **Target:** logS (aqueous solubility)")
                    elif "BindingDB" in selected_option:
                        st.write("- **Dataset:** BindingDB")
                        st.write("- **Model:** Graph Attention Network (GAT) for drug + 1D-CNN for target sequence")
                        st.write("- **Target:** Drug-Target Affinity (p-score)")
                    elif "QM9" in selected_option:
                        st.write("- **Dataset:** QM9")
                        st.write("- **Model:** GCN (Graph Convolutional Network)")
                        st.write("- **Input Representation:** 11-dimensional node features based on PyTorch Geometric QM9")
                        st.write("- **Target:** Dipole Moment (Target index 0)")
                        
            except Exception as e:
                st.error(f"Prediction failed: {str(e)}")
