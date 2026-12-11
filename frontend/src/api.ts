import axios from 'axios';

const api = axios.create({
  baseURL: 'http://127.0.0.1:8000/api',
});

export interface AtomInfo {
  index: number;
  element: string;
  atomic_number: number;
  hybridization: string;
  formal_charge: number;
  aromatic: boolean;
  degree: number;
  implicit_h: number;
  in_ring: boolean;
  neighbors: number[];
}

export interface BondInfo {
  index: number;
  start_atom: number;
  end_atom: number;
  bond_type: string;
  conjugated: boolean;
  in_ring: boolean;
}

export interface MoleculeProfile {
  smiles: string;
  canonical_smiles: string;
  name: string;
  formula: string;
  molecular_weight: string;
  exact_mass: string;
  num_atoms: number;
  num_bonds: number;
  h_bond_donors: number;
  h_bond_acceptors: number;
  logp: string;
  tpsa: string;
  ring_count: number;
  rotatable_bonds: number;
  formal_charge: number;
  stereocenters: number;
  aromatic_atoms: number;
  atoms: AtomInfo[];
  bonds: BondInfo[];
  structure_3d: string;
}

export const analyzeMolecule = async (smiles: string): Promise<MoleculeProfile> => {
  const response = await api.post('/molecule/analyze', { smiles });
  return response.data;
};

export const predictProperty = async (smiles: string, property: string, target_seq?: string) => {
  const response = await api.post('/predict', { smiles, property, target_seq });
  return response.data;
};

export interface AttachableAtomInfo {
  index: number;
  element: string;
  label: string;
  hybridization: string;
  implicit_hs: number;
  aromatic: boolean;
  in_ring: boolean;
  degree: number;
}

export interface LinkerInfo {
  id: string;
  name: string;
  smarts: string;
  formula: string;
  category: string;
  description: string;
}

export interface MoleculeCombineRequest {
  smiles_a: string;
  smiles_b: string;
  strategy?: 'auto' | 'reaction' | 'linker';
  linker_type?: string;
  atom_idx_a?: number | null;
  atom_idx_b?: number | null;
  custom_linker?: string | null;
}

export interface MoleculeCombineResponse {
  combined_smiles: string;
  canonical_smiles: string;
  name: string;
  strategy_used: string;
  reaction_name: string;
  description: string;
  profile: MoleculeProfile;
  parent_a: MoleculeProfile;
  parent_b: MoleculeProfile;
  attachable_atoms_a: AttachableAtomInfo[];
  attachable_atoms_b: AttachableAtomInfo[];
}

export const combineMolecules = async (req: MoleculeCombineRequest): Promise<MoleculeCombineResponse> => {
  const response = await api.post('/molecule/combine', req);
  return response.data;
};

export const fetchLinkers = async (): Promise<LinkerInfo[]> => {
  const response = await api.get('/molecule/linkers');
  return response.data;
};

export const fetchAttachableAtoms = async (smiles: string): Promise<AttachableAtomInfo[]> => {
  const response = await api.post('/molecule/attachable-atoms', { smiles });
  return response.data.atoms;
};

export interface CombinationStep {
  step_number: number;
  molecule_a: string;
  molecule_b: string;
  method: string;
  reaction_name: string;
  base_feasibility: number;
  conditions: string;
  rationale: string;
}

export interface CombinationOption {
  option_id: string;
  combined_smiles: string;
  canonical_smiles: string;
  name: string;
  formula: string;
  molecular_weight: string;
  feasibility_score: number;
  feasibility_tier: string;
  is_real_life_possible: boolean;
  sa_score: number;
  qed: number;
  reaction_summary: string;
  rationale: string;
  warnings: string[];
  steps: CombinationStep[];
}

export interface MultiMoleculeCombineRequest {
  smiles_list: string[];
  strategy?: 'auto' | 'linker' | 'reaction';
  linker_type?: string;
  only_real_life?: boolean;
  max_options?: number;
  custom_linker?: string | null;
  selected_option_smiles?: string | null;
}

export interface MultiMoleculeCombineResponse {
  total_found: number;
  real_life_count: number;
  filter_note: string;
  options: CombinationOption[];
  selected_option: CombinationOption;
  selected_profile: MoleculeProfile;
  parents: MoleculeProfile[];
}

export const combineMultipleMolecules = async (
  req: MultiMoleculeCombineRequest
): Promise<MultiMoleculeCombineResponse> => {
  const response = await api.post('/molecule/combine-multi', req);
  return response.data;
};

