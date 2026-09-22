import streamlit as st
import pandas as pd
from inference import load_model, get_assay_names, predict_smiles
from components import render_molecule, create_prediction_summary_chart, prepare_prediction_dataframe

st.set_page_config(
    page_title="ToxCast-GNN Predictor",
    page_icon="🧬",
    layout="wide"
)

# --- HEADER ---
st.title("🧬 Drug Discovery & Molecular Toxicity Prediction")
st.markdown("""
This application uses a Graph Isomorphism Network with Edge attributes (GINE) to predict molecular activity across 617 ToxCast assays. 
The model takes a molecular graph as input and outputs predicted probabilities for each assay. 
*Note: These predictions indicate likely in vitro assay activity, not a definitive medical diagnosis of human toxicity.*
""")

# --- LOAD MODEL & DATA ---
with st.spinner("Loading model and metadata..."):
    try:
        model, device = load_model()
        assay_names = get_assay_names()
    except Exception as e:
        st.error(f"Failed to load model or data: {e}")
        st.stop()

# --- SIDEBAR ---
with st.sidebar:
    st.header("Model Information")
    st.markdown("""
    **Architecture:** GINEConv
    **Node features:** 19
    **Edge features:** 14
    **Output assays:** 617
    
    **Test Metrics:**
    - Global ROC-AUC: 0.8316
    - Macro ROC-AUC: 0.6368
    
    *Note: ROC-AUC evaluates overall model ranking performance across the test set, it is not a confidence score for an individual prediction.*
    """)

# --- INPUT SECTION ---
st.header("Input Molecule")
st.markdown("Enter a SMILES string to predict its ToxCast assay activity.")

col1, col2 = st.columns([3, 1])
with col1:
    smiles_input = st.text_input("SMILES String", value="CCO", placeholder="e.g. CCO or CC(=O)OC1=CC=CC=C1C(=O)O")
with col2:
    st.markdown("<br>", unsafe_allow_html=True)
    predict_clicked = st.button("Predict Activity", type="primary", use_container_width=True)

st.markdown("**Example Molecules:**")
ex1, ex2, ex3 = st.columns(3)
with ex1:
    if st.button("Ethanol (CCO)", use_container_width=True):
        st.session_state.smiles = "CCO"
with ex2:
    if st.button("Aspirin (CC(=O)OC1=CC=CC=C1C(=O)O)", use_container_width=True):
        st.session_state.smiles = "CC(=O)OC1=CC=CC=C1C(=O)O"
with ex3:
    if st.button("Caffeine (CN1C=NC2=C1C(=O)N(C(=O)N2C)C)", use_container_width=True):
        st.session_state.smiles = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"

# Sync session state with input if an example was clicked
if "smiles" in st.session_state and st.session_state.smiles != smiles_input:
    # This requires a rerun to update the text_input, but we can just use the state value directly
    # Better approach in Streamlit is to use the session state to set the default value of text_input,
    # but since Streamlit runs top-to-bottom, we just proceed with the current smiles_input unless 
    # it was just changed by a button press. We'll handle this by running prediction if clicked.
    pass

# We use smiles_input for the actual prediction logic
if predict_clicked or ("smiles" in st.session_state and st.session_state.smiles != smiles_input and not predict_clicked):
    
    # If a button was clicked to set smiles, use that one. Otherwise use the text input.
    # The text_input doesn't automatically update on the same run when state changes, so we handle it here.
    if "smiles" in st.session_state and not predict_clicked:
        current_smiles = st.session_state.smiles
        st.info("Click 'Predict Activity' to run for the selected example.")
        st.stop()
    else:
        current_smiles = smiles_input

    if not current_smiles:
        st.warning("Please enter a SMILES string.")
        st.stop()

    st.divider()

    # --- MOLECULE SECTION ---
    img, properties = render_molecule(current_smiles)
    
    if img is None:
        st.error(f"Invalid SMILES string: '{current_smiles}'. RDKit could not parse it.")
        st.stop()

    st.header("Molecule Details")
    mol_col1, mol_col2 = st.columns([1, 2])
    
    with mol_col1:
        st.image(img, caption="2D Structure", use_container_width=True)
        
    with mol_col2:
        st.subheader("Properties")
        prop_df = pd.DataFrame(properties.items(), columns=["Property", "Value"])
        st.dataframe(prop_df, hide_index=True, use_container_width=True)

    # --- PREDICTION SECTION ---
    st.divider()
    st.header("Prediction Results")
    
    with st.spinner("Running inference..."):
        try:
            probs = predict_smiles(current_smiles, model, device)
            df = prepare_prediction_dataframe(probs, assay_names)
        except Exception as e:
            st.error(f"Inference failed: {e}")
            st.stop()

    # Summary Metrics
    high_count = len(df[df["Category"] == "High"])
    mod_count = len(df[df["Category"] == "Moderate"])
    low_count = len(df[df["Category"] == "Low"])

    st.subheader("Activity Summary")
    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("High Activity Assays (p ≥ 0.8)", high_count)
    metric2.metric("Moderate Activity Assays (0.5 ≤ p < 0.8)", mod_count)
    metric3.metric("Low Activity Assays (p < 0.5)", low_count)

    # Distribution Chart
    st.plotly_chart(create_prediction_summary_chart(df), use_container_width=True)

    # Top Predictions
    st.subheader("Top Predicted Assays")
    st.dataframe(
        df.head(10).style.format({"Probability": "{:.4f}"}).background_gradient(cmap="Blues", subset=["Probability"]),
        hide_index=True,
        use_container_width=True
    )

    # All Predictions & Download
    st.subheader("All Assay Predictions")
    
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Full Results (CSV)",
        data=csv,
        file_name=f"toxcast_predictions_{current_smiles}.csv",
        mime="text/csv",
    )
    
    with st.expander("View All 617 Assays"):
        st.dataframe(
            df.style.format({"Probability": "{:.4f}"}),
            hide_index=True,
            use_container_width=True
        )
