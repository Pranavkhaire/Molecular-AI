import requests
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.rdMolDescriptors import CalcMolFormula, CalcExactMolWt, CalcTPSA, CalcNumRotatableBonds
from rdkit.Chem import AllChem

import urllib.parse

# Cache for PubChem names to avoid rate limiting
NAME_CACHE = {}

def get_molecule_name(smiles: str) -> str:
    """Fetches the common name of a molecule from PubChem using SMILES."""
    if smiles in NAME_CACHE:
        return NAME_CACHE[smiles]
    
    try:
        # PubChem requires a meaningful User-Agent, otherwise it may throttle/reject requests
        headers = {"User-Agent": "Molecular-AI-App (mailto:developer@example.com)"}
        encoded = urllib.parse.quote(smiles)
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/{encoded}/property/Title/JSON"
        
        # Increased timeout to 10 seconds because PubChem is often slow
        response = requests.get(url, headers=headers, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            if "PropertyTable" in data and "Properties" in data["PropertyTable"]:
                name = data["PropertyTable"]["Properties"][0].get("Title", "Name not available")
                NAME_CACHE[smiles] = name
                return name
        else:
            print(f"PubChem API failed with status {response.status_code} for SMILES: {smiles}")
            print(f"Response text: {response.text}")
            
    except requests.exceptions.Timeout:
        print(f"PubChem API request timed out after 10 seconds for SMILES: {smiles}")
    except Exception as e:
        print(f"Error fetching name from PubChem for {smiles}: {str(e)}")
        
    return "Name not available"

def generate_3d_sdf(mol) -> str:
    """Generates a 3D SDF block for the molecule using RDKit."""
    try:
        mol_3d = Chem.AddHs(mol)
        res = AllChem.EmbedMolecule(mol_3d, randomSeed=42)
        if res == -1:
            # Fallback to 2D
            AllChem.Compute2DCoords(mol_3d)
        else:
            # Optimize
            if AllChem.MMFFHasAllMoleculeParams(mol_3d):
                AllChem.MMFFOptimizeMolecule(mol_3d, maxIters=200)
            elif AllChem.UFFHasAllMoleculeParams(mol_3d):
                AllChem.UFFOptimizeMolecule(mol_3d, maxIters=200)
                
        return Chem.MolToMolBlock(mol_3d)
    except Exception as e:
        return ""

def extract_atom_metadata(mol):
    atoms = []
    for atom in mol.GetAtoms():
        neighbors = [n.GetIdx() for n in atom.GetNeighbors()]
        atoms.append({
            "index": atom.GetIdx(),
            "element": atom.GetSymbol(),
            "atomic_number": atom.GetAtomicNum(),
            "hybridization": str(atom.GetHybridization()),
            "formal_charge": atom.GetFormalCharge(),
            "aromatic": atom.GetIsAromatic(),
            "degree": atom.GetDegree(),
            "implicit_h": atom.GetNumImplicitHs(),
            "in_ring": atom.IsInRing(),
            "neighbors": neighbors
        })
    return atoms

def extract_bond_metadata(mol):
    bonds = []
    for bond in mol.GetBonds():
        bonds.append({
            "index": bond.GetIdx(),
            "start_atom": bond.GetBeginAtomIdx(),
            "end_atom": bond.GetEndAtomIdx(),
            "bond_type": str(bond.GetBondType()),
            "conjugated": bond.GetIsConjugated(),
            "in_ring": bond.IsInRing()
        })
    return bonds

def analyze_molecule(smiles: str):
    """Parses a SMILES string and returns all required metadata for the frontend."""
    smiles = smiles.strip()
    if not smiles:
        raise ValueError("Empty SMILES string.")
        
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles}")
        
    canonical = Chem.MolToSmiles(mol)
    name = get_molecule_name(canonical)
    
    # Calculate extra properties requested
    stereocenters = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    aromatic_atoms = sum(1 for atom in mol.GetAtoms() if atom.GetIsAromatic())
    
    sdf_block = generate_3d_sdf(mol)
    
    # We use the generated 3D mol for atom/bond extraction so coordinates match, but wait, 
    # the 3D mol has added Hydrogens! We should extract metadata from the 3D mol so the indices align 
    # with the 3D visualization.
    mol_3d = Chem.MolFromMolBlock(sdf_block, removeHs=False)
    if mol_3d:
        atoms = extract_atom_metadata(mol_3d)
        bonds = extract_bond_metadata(mol_3d)
    else:
        atoms = extract_atom_metadata(mol)
        bonds = extract_bond_metadata(mol)
        
    return {
        "smiles": smiles,
        "canonical_smiles": canonical,
        "name": name,
        "formula": CalcMolFormula(mol),
        "molecular_weight": f"{Descriptors.MolWt(mol):.2f}",
        "exact_mass": f"{CalcExactMolWt(mol):.4f}",
        "num_atoms": mol.GetNumAtoms(), # Original heavy atoms
        "num_bonds": mol.GetNumBonds(),
        "h_bond_donors": Descriptors.NumHDonors(mol),
        "h_bond_acceptors": Descriptors.NumHAcceptors(mol),
        "logp": f"{Descriptors.MolLogP(mol):.2f}",
        "tpsa": f"{CalcTPSA(mol):.2f}",
        "ring_count": mol.GetRingInfo().NumRings(),
        "rotatable_bonds": CalcNumRotatableBonds(mol),
        "formal_charge": Chem.GetFormalCharge(mol),
        "stereocenters": stereocenters,
        "aromatic_atoms": aromatic_atoms,
        "atoms": atoms,
        "bonds": bonds,
        "structure_3d": sdf_block
    }
