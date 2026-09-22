import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw

def render_molecule(smiles):
    """Render RDKit molecule as an image and calculate basic properties."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
        
    # Generate image
    img = Draw.MolToImage(mol, size=(400, 400))
    
    # Calculate properties
    properties = {
        "Formula": Descriptors.rdMolDescriptors.CalcMolFormula(mol),
        "Molecular Weight": f"{Descriptors.MolWt(mol):.2f} Da",
        "Atoms": mol.GetNumAtoms(),
        "Bonds": mol.GetNumBonds(),
        "H-Bond Donors": Descriptors.NumHDonors(mol),
        "H-Bond Acceptors": Descriptors.NumHAcceptors(mol),
        "LogP": f"{Descriptors.MolLogP(mol):.2f}"
    }
    
    return img, properties

def create_prediction_summary_chart(df):
    """Create a Plotly distribution chart of the predictions."""
    fig = px.histogram(
        df, 
        x="Probability", 
        nbins=50,
        title="Distribution of Predicted Assay Activity",
        labels={"Probability": "Predicted Probability", "count": "Number of Assays"},
        color_discrete_sequence=["#1f77b4"]
    )
    
    fig.update_layout(
        xaxis_title="Predicted Probability",
        yaxis_title="Number of Assays",
        template="plotly_white",
        bargap=0.1
    )
    
    # Add vertical lines for thresholds
    fig.add_vline(x=0.5, line_dash="dash", line_color="orange", annotation_text="Moderate (>0.5)")
    fig.add_vline(x=0.8, line_dash="dash", line_color="red", annotation_text="High (>0.8)")
    
    return fig

def prepare_prediction_dataframe(probs, assay_names):
    """Convert probabilities array to a sorted DataFrame with categories."""
    df = pd.DataFrame({
        "Assay Name": assay_names,
        "Probability": probs
    })
    
    def get_category(p):
        if p >= 0.8:
            return "High"
        elif p >= 0.5:
            return "Moderate"
        else:
            return "Low"
            
    df["Category"] = df["Probability"].apply(get_category)
    df = df.sort_values("Probability", ascending=False).reset_index(drop=True)
    return df
