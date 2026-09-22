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
