import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
from integrated_app.utils import validate_smiles, get_molecule_info, draw_molecule_2d
from integrated_app.registry import PROPERTY_GROUPS, get_all_properties, get_adapter

from backend.services.combiner import combine_molecules, LINKER_LIBRARY, get_attachable_atoms
from rdkit import Chem

st.set_page_config(page_title="Molecular AI Platform", layout="wide")

st.title("Molecular AI Platform")
st.subheader("Graph Neural Network Based Molecular Property Prediction")
st.markdown("---")

tab_single, tab_combine = st.tabs(["Single Molecule Analysis", "🧬 Combine Two Molecules (Hybrid Synthesizer)"])

with tab_single:
    # STEP 1: MOLECULE INPUT
    st.header("Step 1: Molecule Input")
    smiles_input = st.text_input("Enter a SMILES string:", "CC(=O)OC1=CC=CC=C1C(=O)O", key="single_smiles")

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

    selected_option = st.selectbox("Select Property ▼", formatted_options, key="single_prop")
    is_valid_property = selected_option and not selected_option.startswith("---")

    # STEP 3: ADDITIONAL INPUTS
    target_seq = ""
    if is_valid_property and selected_option.startswith("BindingDB"):
        st.header("Step 3: Additional Inputs")
        st.info("The selected Drug-Target Interaction model requires the amino acid sequence of the target protein.")
        target_seq = st.text_area("Target / Protein (Amino Acid Sequence):", "", key="single_target")

    st.markdown("---")

    # STEP 4: PREDICT
    if st.button("🔬 Predict", disabled=not (validated_mol and is_valid_property), key="single_predict_btn"):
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
                        st.metric(label=f"Predicted p{endpoint} (-log10 M)", value=f"{result['p_score']:.4f}")
                        st.metric(label="Concentration", value=f"{result['concentration']} {result['unit']}")
                        st.write(f"**Affinity Tier:** {result['affinity_tier']}")
                        
                    elif "QM9" in selected_option:
                        st.subheader("QM9 Molecular Property Prediction")
                        st.metric(label="Predicted Dipole Moment", value=f"{result['Dipole Moment']:.6f} {result['Unit']}")

                    st.markdown("---")
                    
                    with st.expander("About this prediction"):
                        if "ToxCast" in selected_option:
                            st.write("- **Dataset:** ToxCast | **Model:** GINE")
                        elif "Delaney" in selected_option:
                            st.write("- **Dataset:** ESOL (Delaney) | **Model:** GAT")
                        elif "BindingDB" in selected_option:
                            st.write("- **Dataset:** BindingDB | **Model:** Hybrid GAT + 1D-CNN")
                        elif "QM9" in selected_option:
                            st.write("- **Dataset:** QM9 | **Model:** Molecular GCN")
                            
                except Exception as e:
                    st.error(f"Prediction failed: {str(e)}")

with tab_combine:
    st.header("🧬 Combine Two Molecules & Predict Hybrid Properties")
    st.markdown(
        "Synthesize hybrid conjugate molecules by joining two parent compounds through "
        "**Linker Conjugation** or **Chemical Condensation (Amide / Ester)**, then inspect the combined molecule's "
        "properties including **ToxCast Activity**, **Solubility (LogS)**, **BindingDB Affinity**, and **QM9 Dipole Moment**."
    )

    colA, colB = st.columns(2)
    with colA:
        st.subheader("Molecule A")
        smiles_a = st.text_input("SMILES A:", "CC(=O)Oc1ccccc1C(=O)O", key="combine_a")
        st.caption("Default: Aspirin")
        
    with colB:
        st.subheader("Molecule B")
        smiles_b = st.text_input("SMILES B:", "CC(=O)Nc1ccc(O)cc1", key="combine_b")
        st.caption("Default: Paracetamol")

    st.markdown("### Coupling Configuration")
    cfg_col1, cfg_col2 = st.columns(2)
    with cfg_col1:
        strategy_choice = st.selectbox(
            "Conjugation Strategy:",
            ["Auto Smart (Detect Reaction or Linker)", "Linker Conjugation", "Synthetic Condensation (Amide / Ester)"],
            key="combine_strat"
        )
    with cfg_col2:
        linker_names = [f"{l['name']} [{l['formula']}]" for l in LINKER_LIBRARY]
        linker_choice = st.selectbox("Linker Bridge:", linker_names, key="combine_linker")
        chosen_linker_id = LINKER_LIBRARY[linker_names.index(linker_choice)]["id"]

    strategy_code = "auto"
    if "Linker" in strategy_choice:
        strategy_code = "linker"
    elif "Synthetic" in strategy_choice:
        strategy_code = "reaction"

    if st.button("✨ Synthesize & Combine Molecules", key="btn_do_combine"):
        try:
            with st.spinner("Executing chemical conjugation..."):
                comb_res = combine_molecules(
                    smiles_a=smiles_a,
                    smiles_b=smiles_b,
                    strategy=strategy_code,
                    linker_type=chosen_linker_id
                )
                st.session_state["combined_result"] = comb_res
                st.success(f"Synthesized: {comb_res['name']}")
        except Exception as e:
            st.error(f"Combination failed: {str(e)}")

    if "combined_result" in st.session_state:
        res = st.session_state["combined_result"]
        comb_smiles = res["combined_smiles"]
        comb_mol = Chem.MolFromSmiles(comb_smiles)

        st.markdown("---")
        st.header(f"Combined Molecule: {res['name']}")
        st.info(f"**Reaction:** {res['reaction_name']} | **SMILES:** `{comb_smiles}`")

        c_view1, c_view2 = st.columns([1, 2])
        with c_view1:
            if comb_mol:
                c_img = draw_molecule_2d(comb_mol)
                if c_img:
                    st.image(c_img, caption="2D Structure of Combined Hybrid Molecule")
        with c_view2:
            st.markdown("### Physicochemical Properties")
            p = res["profile"]
            pa = res["parent_a"]
            pb = res["parent_b"]

            st.write(f"- **Formula:** {p['formula']}")
            st.write(f"- **Molecular Weight:** {p['molecular_weight']} Da (Parent A: {pa['molecular_weight']} Da, Parent B: {pb['molecular_weight']} Da)")
            st.write(f"- **Calculated LogP:** {p['logp']} (Parent A: {pa['logp']}, Parent B: {pb['logp']})")
            st.write(f"- **Polar Surface Area (TPSA):** {p['tpsa']} Å² (Parent A: {pa['tpsa']} Å², Parent B: {pb['tpsa']} Å²)")
            st.write(f"- **H-Bond Donors / Acceptors:** {p['h_bond_donors']} / {p['h_bond_acceptors']}")
            st.write(f"- **Rotatable Bonds:** {p['rotatable_bonds']}")

        st.markdown("---")
        st.header("Step 3: Predict Properties of the Combined Molecule")

        c_prop_options = []
        for group, props in PROPERTY_GROUPS.items():
            c_prop_options.append(f"--- {group} ---")
            for prop in props:
                c_prop_options.append(prop)

        comb_selected_prop = st.selectbox("Select Property for Combined Molecule ▼", c_prop_options, key="comb_prop_select")
        is_comb_prop_valid = comb_selected_prop and not comb_selected_prop.startswith("---")

        comb_target_seq = ""
        if is_comb_prop_valid and comb_selected_prop.startswith("BindingDB"):
            comb_target_seq = st.text_area(
                "Target Protein Sequence:",
                "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHHYREQIKRVKDSEDVPMVLVGNKCDLPSRTVDTKQAQDLARSYGIPFIETSAKTRQRVEDAFYTLVREIRQYRLKKISKEEKTPGCVKIKKCIIM",
                key="comb_target_seq"
            )

        if st.button("🔮 Predict on Combined Molecule", disabled=not is_comb_prop_valid, key="btn_comb_predict"):
            with st.spinner("Running AI model prediction on combined molecule..."):
                try:
                    c_adapter = get_adapter(comb_selected_prop)
                    if comb_selected_prop.startswith("BindingDB"):
                        c_pred_res = c_adapter.predict(comb_smiles, comb_target_seq)
                    else:
                        c_pred_res = c_adapter.predict(comb_smiles)

                    st.success("Prediction complete!")
                    st.subheader(f"Results for Combined Molecule: {comb_selected_prop}")

                    if "ToxCast" in comb_selected_prop:
                        df_comb = pd.DataFrame(c_pred_res)
                        st.dataframe(df_comb.head(10), use_container_width=True)
                        with st.expander("View all 617 assay predictions for combined molecule"):
                            st.dataframe(df_comb, use_container_width=True)
                        high_act = sum(1 for r in c_pred_res if r["Probability"] >= 0.8)
                        st.write(f"Number of highly predicted assay activities (>= 0.8): **{high_act}**")

                    elif "Delaney" in comb_selected_prop:
                        st.metric(label="Predicted LogS (Solubility)", value=f"{c_pred_res['logS']:.4f}")
                        st.metric(label="Aqueous Solubility (mol/L)", value=f"{c_pred_res['solubility_mol_L']:.4e}")

                    elif "BindingDB" in comb_selected_prop:
                        ep = comb_selected_prop.split("—")[1].strip()
                        st.metric(label=f"Predicted p{ep}", value=f"{c_pred_res['p_score']:.4f}")
                        st.metric(label="Target Concentration", value=f"{c_pred_res['concentration']} {c_pred_res['unit']}")
                        st.write(f"**Affinity Tier:** {c_pred_res['affinity_tier']}")

                    elif "QM9" in comb_selected_prop:
                        st.metric(label="Predicted Dipole Moment", value=f"{c_pred_res['Dipole Moment']:.6f} {c_pred_res['Unit']}")

                except Exception as e:
                    st.error(f"Prediction failed on combined molecule: {str(e)}")
