import React, { useState } from 'react';
import { predictProperty } from '../api';
import type { MoleculeProfile } from '../api';
import styles from './PropertyDashboard.module.css';
import { ToxCastDashboard } from './ToxCastDashboard';
import { FlaskConical, Droplets, Target, Atom, Loader2 } from 'lucide-react';

interface PropertyDashboardProps {
  molecule: MoleculeProfile;
}

const MODELS = [
  {
    id: "ToxCast Assay Activity",
    title: "ToxCast",
    icon: <FlaskConical size={24} className={styles.iconTox} />,
    desc: "Predict activity across 617 assays",
    meta: { model: "GINE", nodes: 19, edges: 14, eval: "Global ROC-AUC 0.8316" }
  },
  {
    id: "Delaney / ESOL Solubility",
    title: "Solubility",
    icon: <Droplets size={24} className={styles.iconSol} />,
    desc: "Delaney / ESOL aqueous solubility",
    meta: { model: "GCN", nodes: 74, eval: "RMSE 0.98 LogS" }
  },
  {
    id: "BindingDB",
    title: "Drug Binding",
    icon: <Target size={24} className={styles.iconBind} />,
    desc: "Target affinity (BindingDB)",
    meta: { model: "GAT-DTA", eval: "Concordance Index > 0.8" }
  },
  {
    id: "QM9 — Dipole Moment",
    title: "Quantum",
    icon: <Atom size={24} className={styles.iconQm} />,
    desc: "QM9 Dipole Moment",
    meta: { model: "GCN", eval: "MAE 0.42 Debye" }
  }
];

export const PropertyDashboard: React.FC<PropertyDashboardProps> = ({ molecule }) => {
  const [selectedModel, setSelectedModel] = useState<string | null>(null);
  const [bindingEndpoint, setBindingEndpoint] = useState<string>('BindingDB — Kd');
  const [targetSeq, setTargetSeq] = useState<string>('');
  
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  const handleSelectModel = (id: string) => {
    setSelectedModel(id);
    setResult(null);
    setError(null);
  };

  const handlePredict = async () => {
    if (!selectedModel) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const propToPredict = selectedModel === 'BindingDB' ? bindingEndpoint : selectedModel;
      const res = await predictProperty(molecule.canonical_smiles, propToPredict, targetSeq);
      setResult(res.result);
    } catch (err: any) {
      setError(err.response?.data?.detail || err.message || 'Prediction failed');
    } finally {
      setLoading(false);
    }
  };

  const activeModel = MODELS.find(m => m.id === selectedModel);

  return (
    <div className={styles.container}>
      <h2 className={styles.title}>What do you want to investigate?</h2>
      
      <div className={styles.modelSelector}>
        {MODELS.map(m => (
          <button 
            key={m.id}
            className={`${styles.modelCard} ${selectedModel === m.id ? styles.modelCardActive : ''}`}
            onClick={() => handleSelectModel(m.id)}
          >
            <div className={styles.modelIcon}>{m.icon}</div>
            <div className={styles.modelInfo}>
              <h4>{m.title}</h4>
              <p>{m.desc}</p>
            </div>
          </button>
        ))}
      </div>

      {selectedModel && (
        <div className={styles.predictionControl}>
          <div className={styles.controlsRow}>
            {selectedModel === 'BindingDB' && (
              <>
                <div className={styles.field}>
                  <label>Endpoint</label>
                  <select value={bindingEndpoint} onChange={e => setBindingEndpoint(e.target.value)}>
                    <option value="BindingDB — Kd">Kd</option>
                    <option value="BindingDB — Ki">Ki</option>
                    <option value="BindingDB — IC50">IC50</option>
                    <option value="BindingDB — EC50">EC50</option>
                  </select>
                </div>
                <div className={styles.field}>
                  <label>Target Amino Acid Sequence</label>
                  <input 
                    type="text" 
                    value={targetSeq} 
                    onChange={e => setTargetSeq(e.target.value)} 
                    placeholder="e.g. MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGET..."
                    className={styles.textInput}
                  />
                </div>
              </>
            )}
            
            <button 
              className={styles.predictBtn} 
              onClick={handlePredict}
              disabled={loading || (selectedModel === 'BindingDB' && !targetSeq)}
            >
              {loading ? <Loader2 className="animate-spin" size={20} /> : 'Run AI Prediction'}
            </button>
          </div>
        </div>
      )}

      {error && <div className={styles.error}>{error}</div>}

      {result && activeModel && (
        <div className={styles.resultsArea}>
          {activeModel.id === 'ToxCast Assay Activity' && <ToxCastDashboard data={result} />}
          
          {activeModel.id === 'Delaney / ESOL Solubility' && result.logS !== undefined && (
            <div className={styles.resultCard}>
              <h3>Predicted Solubility (LogS)</h3>
              <div className={styles.metricValueWrapper}>
                <span className={styles.metricValue}>{result.logS.toFixed(4)}</span>
                <span className={styles.unit}>log mol/L</span>
              </div>
            </div>
          )}

          {activeModel.id === 'BindingDB' && result.p_score !== undefined && (
            <div className={styles.resultCard}>
              <h3>Predicted Target Affinity ({bindingEndpoint.split('—')[1].trim()})</h3>
              <div className={styles.metricValueWrapper}>
                <span className={styles.metricValue}>{result.p_score.toFixed(4)}</span>
                <span className={styles.unit}>p{bindingEndpoint.split('—')[1].trim()}</span>
              </div>
              <div style={{ marginTop: '0.5rem', color: 'var(--text-muted)' }}>
                Affinity Tier: <strong style={{ color: '#fff' }}>{result.affinity_tier}</strong>
              </div>
            </div>
          )}

          {activeModel.id === 'QM9 — Dipole Moment' && result["Dipole Moment"] !== undefined && (
            <div className={styles.resultCard}>
              <h3>Predicted Dipole Moment</h3>
              <div className={styles.metricValueWrapper}>
                <span className={styles.metricValue}>{result["Dipole Moment"].toFixed(4)}</span>
                <span className={styles.unit}>Debye</span>
              </div>
            </div>
          )}
          
          {/* Model Information Metadata Footer */}
          <div className={styles.modelMetadata}>
            <h5>MODEL INFORMATION</h5>
            <div className={styles.metaGrid}>
              <div className={styles.metaItem}>
                <span>Architecture</span>
                <strong>{activeModel.meta.model}</strong>
              </div>
              {activeModel.meta.nodes && (
                <div className={styles.metaItem}>
                  <span>Node Features</span>
                  <strong>{activeModel.meta.nodes}</strong>
                </div>
              )}
              {activeModel.meta.edges && (
                <div className={styles.metaItem}>
                  <span>Edge Features</span>
                  <strong>{activeModel.meta.edges}</strong>
                </div>
              )}
              <div className={styles.metaItem}>
                <span>Evaluation</span>
                <strong>{activeModel.meta.eval}</strong>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
