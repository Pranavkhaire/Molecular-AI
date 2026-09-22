import React, { useState, useEffect } from 'react';
import type { MoleculeProfile } from '../api';
import { predictProperty } from '../api';
import MoleculeViewer3D from './MoleculeViewer3D';
import styles from './ComparisonGrid.module.css';
import { Trash2, Loader2 } from 'lucide-react';

interface ComparisonGridProps {
  molecules: MoleculeProfile[];
  onRemove: (canonicalSmiles: string) => void;
}

const ComparisonGrid: React.FC<ComparisonGridProps> = ({ molecules, onRemove }) => {
  const [predictions, setPredictions] = useState<Record<string, any>>({});
  const [loadingPreds, setLoadingPreds] = useState<Record<string, boolean>>({});

  useEffect(() => {
    // Fetch basic AI properties for each molecule that hasn't been fetched yet
    molecules.forEach(async (mol) => {
      const smiles = mol.canonical_smiles;
      if (!predictions[smiles] && !loadingPreds[smiles]) {
        setLoadingPreds(prev => ({ ...prev, [smiles]: true }));
        try {
          const [solRes, qm9Res, bindRes] = await Promise.all([
            predictProperty(smiles, "Delaney / ESOL Solubility").catch(() => null),
            predictProperty(smiles, "QM9 — Dipole Moment").catch(() => null),
            predictProperty(smiles, "BindingDB — Kd", "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGET").catch(() => null)
          ]);
          
          let toxCount = null;
          let toxSummary = '';
          try {
             const toxRes = await predictProperty(smiles, "ToxCast Assay Activity");
             if (toxRes && toxRes.result) {
               const high = toxRes.result.filter((r: any) => r.Probability >= 0.8);
               toxCount = high.length;
               if (high.length > 0) {
                 toxSummary = high.slice(0, 2).map((r: any) => r.Assay).join(", ");
                 if (high.length > 2) toxSummary += "...";
               }
             }
          } catch (e) {}

          setPredictions(prev => ({
            ...prev,
            [smiles]: {
              solubility: solRes?.result?.logS,
              dipole: qm9Res?.result?.["Dipole Moment"],
              binding: bindRes?.result?.p_score,
              toxHigh: toxCount,
              toxSummary: toxSummary
            }
          }));
        } finally {
          setLoadingPreds(prev => ({ ...prev, [smiles]: false }));
        }
      }
    });
  }, [molecules]);
  if (molecules.length === 0) {
    return (
      <div className={styles.emptyState}>
        <h3>No molecules to compare</h3>
        <p>Analyze some molecules first to add them to your session library.</p>
      </div>
    );
  }

  return (
    <div className={styles.container}>
      <h2 className={styles.title}>Compare Molecules</h2>
      
      <div className={styles.gridContainer}>
        {molecules.map(mol => (
          <div key={mol.canonical_smiles} className={styles.molCol}>
            <div className={styles.cardHeader}>
              <div>
                <h3 className={styles.molName}>{mol.name}</h3>
                <div className={styles.molSmiles} title={mol.canonical_smiles}>
                  {mol.canonical_smiles.length > 25 ? mol.canonical_smiles.substring(0,25)+'...' : mol.canonical_smiles}
                </div>
              </div>
              <button 
                className={styles.removeBtn} 
                onClick={() => onRemove(mol.canonical_smiles)}
                title="Remove from comparison"
              >
                <Trash2 size={16} />
              </button>
            </div>
            
            <div className={styles.viewerWrapper}>
              <MoleculeViewer3D 
                sdfBlock={mol.structure_3d}
                atoms={mol.atoms}
              />
            </div>
            
            <div className={styles.propertiesTable}>
              <div className={styles.propRow}>
                <span className={styles.propLabel}>Formula</span>
                <span className={styles.propValue}>{mol.formula}</span>
              </div>
              <div className={styles.propRow}>
                <span className={styles.propLabel}>Mol. Weight</span>
                <span className={styles.propValue}>{mol.molecular_weight}</span>
              </div>
              <div className={styles.propRow}>
                <span className={styles.propLabel}>LogP</span>
                <span className={styles.propValue}>{mol.logp}</span>
              </div>
              <div className={styles.propRow}>
                <span className={styles.propLabel}>TPSA</span>
                <span className={styles.propValue}>{mol.tpsa}</span>
              </div>
              <div className={styles.propRow}>
                <span className={styles.propLabel}>HBD / HBA</span>
                <span className={styles.propValue}>{mol.h_bond_donors} / {mol.h_bond_acceptors}</span>
              </div>
              <div className={styles.propRow}>
                <span className={styles.propLabel}>Rotatable Bonds</span>
                <span className={styles.propValue}>{mol.rotatable_bonds}</span>
              </div>
              
              <div className={styles.sectionDivider}>AI Predictions</div>
              
              {loadingPreds[mol.canonical_smiles] ? (
                <div className={styles.loadingRow}>
                  <Loader2 className="animate-spin" size={16} /> Fetching AI models...
                </div>
              ) : (
                <>
                  <div className={styles.propRow}>
                    <span className={styles.propLabel}>ToxCast (High Act.)</span>
                    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: '0.25rem' }}>
                      <span className={styles.propValue} style={{ color: 'var(--danger)' }}>
                        {predictions[mol.canonical_smiles]?.toxHigh ?? 'N/A'} assays
                      </span>
                      {predictions[mol.canonical_smiles]?.toxSummary && (
                        <span style={{ fontSize: '0.75rem', color: 'rgba(255,255,255,0.5)', maxWidth: '180px', textAlign: 'right', lineHeight: '1.2' }}>
                          {predictions[mol.canonical_smiles].toxSummary}
                        </span>
                      )}
                    </div>
                  </div>
                  <div className={styles.propRow}>
                    <span className={styles.propLabel}>Solubility (LogS)</span>
                    <span className={styles.propValue} style={{ color: 'var(--accent-primary)' }}>
                      {predictions[mol.canonical_smiles]?.solubility?.toFixed(2) ?? 'N/A'}
                    </span>
                  </div>
                  <div className={styles.propRow}>
                    <span className={styles.propLabel}>Binding (pKd)</span>
                    <span className={styles.propValue} style={{ color: 'var(--purple-primary)' }}>
                      {predictions[mol.canonical_smiles]?.binding?.toFixed(2) ?? 'N/A'}
                    </span>
                  </div>
                  <div className={styles.propRow}>
                    <span className={styles.propLabel}>QM9 (Dipole)</span>
                    <span className={styles.propValue} style={{ color: 'var(--success)' }}>
                      {predictions[mol.canonical_smiles]?.dipole?.toFixed(2) ?? 'N/A'} D
                    </span>
                  </div>
                </>
              )}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};

export default ComparisonGrid;
