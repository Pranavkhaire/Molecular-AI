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

class MoleculeCombineRequest(BaseModel):
    smiles_a: str = Field(..., description="SMILES string of Parent Molecule A")
    smiles_b: str = Field(..., description="SMILES string of Parent Molecule B")
    strategy: Optional[str] = Field("auto", description="'auto', 'reaction', or 'linker'")
    linker_type: Optional[str] = Field("direct", description="Identifier of the linker from LINKER_LIBRARY")
    atom_idx_a: Optional[int] = Field(None, description="Optional atom index in Molecule A to attach")
    atom_idx_b: Optional[int] = Field(None, description="Optional atom index in Molecule B to attach")
    custom_linker: Optional[str] = Field(None, description="Custom SMARTS string with two dummy atoms '*'")

class AttachableAtomInfo(BaseModel):
    index: int
    element: str
    label: str
    hybridization: str
    implicit_hs: int
    aromatic: bool
    in_ring: bool
    degree: int

class AttachableAtomsRequest(BaseModel):
    smiles: str

class AttachableAtomsResponse(BaseModel):
    smiles: str
    atoms: List[AttachableAtomInfo]

class LinkerInfo(BaseModel):
    id: str
    name: str
    smarts: str
    formula: str
    category: str
    description: str

class MoleculeCombineResponse(BaseModel):
    combined_smiles: str
    canonical_smiles: str
    name: str
    strategy_used: str
    reaction_name: str
    description: str
    profile: MoleculeAnalyzeResponse
    parent_a: MoleculeAnalyzeResponse
    parent_b: MoleculeAnalyzeResponse
    attachable_atoms_a: List[AttachableAtomInfo]
    attachable_atoms_b: List[AttachableAtomInfo]

class MultiMoleculeCombineRequest(BaseModel):
    smiles_list: List[str] = Field(..., min_length=2, max_length=6, description="List of 2 to 6 SMILES strings to combine")
    strategy: Optional[str] = Field("auto", description="'auto', 'reaction', or 'linker'")
    linker_type: Optional[str] = Field("direct", description="Preferred linker from LINKER_LIBRARY")
    only_real_life: Optional[bool] = Field(True, description="Prioritize real-life feasible pathways (>= 50%)")
    max_options: Optional[int] = Field(8, description="Maximum number of ranked options to return")
    custom_linker: Optional[str] = Field(None, description="Custom SMARTS string with two dummy atoms '*'")
    selected_option_smiles: Optional[str] = Field(None, description="Specific option SMILES to inspect")

class CombinationStep(BaseModel):
    step_number: int
    molecule_a: str
    molecule_b: str
    method: str
    reaction_name: str
    base_feasibility: float
    conditions: str
    rationale: str

class CombinationOption(BaseModel):
    option_id: str
    combined_smiles: str
    canonical_smiles: str
    name: str
    formula: str
    molecular_weight: str
    feasibility_score: float
    feasibility_tier: str
    is_real_life_possible: bool
    sa_score: float
    qed: float
    reaction_summary: str
    rationale: str
    warnings: List[str]
    steps: List[CombinationStep]

class MultiMoleculeCombineResponse(BaseModel):
    total_found: int
    real_life_count: int
    filter_note: str
    options: List[CombinationOption]
    selected_option: CombinationOption
    selected_profile: MoleculeAnalyzeResponse
    parents: List[MoleculeAnalyzeResponse]

