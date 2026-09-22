import io
from PIL import Image
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem import Draw

def validate_smiles(smiles: str):
    """
    Validates a SMILES string and returns the RDKit Mol object and canonical SMILES.
    Raises ValueError if invalid.
    """
    smiles = smiles.strip()
    if not smiles:
        raise ValueError("Empty SMILES string.")
    
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles}")
        
    canonical = Chem.MolToSmiles(mol)
    return mol, canonical

def get_molecule_info(mol):
    """
    Computes basic properties for a given RDKit Mol object.
    Returns a dictionary of properties.
    """
    info = {
        "Formula": CalcMolFormula(mol),
        "Molecular Weight": f"{Descriptors.MolWt(mol):.2f} g/mol",
        "Number of Atoms": mol.GetNumAtoms(),
        "Number of Bonds": mol.GetNumBonds(),
        "H-Bond Donors": Descriptors.NumHDonors(mol),
        "H-Bond Acceptors": Descriptors.NumHAcceptors(mol),
        "LogP": f"{Descriptors.MolLogP(mol):.2f}"
    }
    return info

def draw_molecule_2d(mol):
    """
    Generates a 2D image of the molecule using RDKit.
    Returns a PIL Image.
    """
    try:
        img = Draw.MolToImage(mol, size=(400, 300))
        return img
    except Exception as e:
        return None
