from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class MoleculeAnalyzeRequest(BaseModel):
    smiles: str = Field(..., description="The SMILES string of the molecule to analyze")

class AtomInfo(BaseModel):
    index: int
    element: str
    atomic_number: int
    hybridization: str
    formal_charge: int
    aromatic: bool
    degree: int
    implicit_h: int
    in_ring: bool
    neighbors: List[int]

class BondInfo(BaseModel):
    index: int
    start_atom: int
    end_atom: int
    bond_type: str
    conjugated: bool
    in_ring: bool

class MoleculeAnalyzeResponse(BaseModel):
    smiles: str
    canonical_smiles: str
    name: str
    formula: str
    molecular_weight: str
    num_atoms: int
    num_bonds: int
    h_bond_donors: int
    h_bond_acceptors: int
    logp: str
    tpsa: str
    exact_mass: str
    ring_count: int
    rotatable_bonds: int
    formal_charge: int
    stereocenters: int
    aromatic_atoms: int
    atoms: List[AtomInfo]
    bonds: List[BondInfo]
    structure_3d: str

class PredictionRequest(BaseModel):
    smiles: str
    property: str = Field(..., description="The property identifier from the registry")
    target_seq: Optional[str] = Field(None, description="Target protein sequence for DTA models")

class PredictionResponse(BaseModel):
    property: str
    result: Any
