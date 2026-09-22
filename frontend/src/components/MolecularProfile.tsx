import React from 'react';
import type { MoleculeProfile } from '../api';
import styles from './MolecularProfile.module.css';

interface MolecularProfileProps {
  molecule: MoleculeProfile;
}

export const MolecularProfile: React.FC<MolecularProfileProps> = ({ molecule }) => {
  return (
    <div className={styles.container}>
      <div className={styles.header}>
        <h2 className={styles.name}>{molecule.name}</h2>
        <div className={styles.smiles}>{molecule.canonical_smiles}</div>
      </div>

      <div className={styles.grid}>
        <div className={styles.card}>
          <span className={styles.label}>Formula</span>
          <span className={styles.value}>{molecule.formula}</span>
        </div>
        <div className={styles.card}>
          <span className={styles.label}>Mol. Weight</span>
          <span className={styles.value}>{molecule.molecular_weight} <span className={styles.unit}>Da</span></span>
        </div>
        <div className={styles.card}>
          <span className={styles.label}>LogP</span>
          <span className={styles.value}>{molecule.logp}</span>
        </div>
        <div className={styles.card}>
          <span className={styles.label}>TPSA</span>
          <span className={styles.value}>{molecule.tpsa}</span>
        </div>
        <div className={styles.card}>
          <span className={styles.label}>HBD / HBA</span>
          <span className={styles.value}>{molecule.h_bond_donors} <span className={styles.unit}>/</span> {molecule.h_bond_acceptors}</span>
        </div>
        <div className={styles.card}>
          <span className={styles.label}>Rotatable Bonds</span>
          <span className={styles.value}>{molecule.rotatable_bonds}</span>
        </div>
        <div className={styles.card}>
          <span className={styles.label}>Ring Count</span>
          <span className={styles.value}>{molecule.ring_count}</span>
        </div>
        <div className={styles.card}>
          <span className={styles.label}>Atoms / Bonds</span>
          <span className={styles.value}>{molecule.atoms.length} <span className={styles.unit}>/</span> {molecule.bonds ? molecule.bonds.length : 'N/A'}</span>
        </div>
      </div>
    </div>
  );
};
