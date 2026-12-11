import React, { useState, useEffect } from 'react';
import styles from './MoleculeCombiner.module.css';
import {
  combineMultipleMolecules,
  fetchLinkers,
  analyzeMolecule,
} from '../api';
import type {
  MoleculeProfile,
  MultiMoleculeCombineResponse,
  CombinationOption,
  LinkerInfo,
} from '../api';
import MoleculeViewer3D from './MoleculeViewer3D';
import { MolecularProfile } from './MolecularProfile';
import { PropertyDashboard } from './PropertyDashboard';
import {
  GitMerge,
  Sparkles,
  Loader2,
  Check,
  Copy,
  ExternalLink,
  PlusCircle,
  FlaskConical,
  Scale,
  Trash2,
  Plus,
  ShieldCheck,
  AlertTriangle,
} from 'lucide-react';

interface MoleculeCombinerProps {
  onInspectInAnalyze?: (molecule: MoleculeProfile) => void;
  onSaveToCompare?: (molecule: MoleculeProfile) => void;
}

interface MoleculeSlot {
  id: string;
  smiles: string;
}

const PRESET_COMBINATIONS = [
  {
    name: '3-Drug Hybrid: Aspirin + Glucosamine + Paracetamol',
    molecules: [
      'CC(=O)Oc1ccccc1C(=O)O',       // Aspirin
      'C(C1C(C(C(C(O1)O)N)O)O)O',    // Glucosamine
      'CC(=O)Nc1ccc(O)cc1',          // Paracetamol
    ],
    strategy: 'auto' as const,
    linker: 'peg2',
    desc: 'Triple analgesic, anti-inflammatory & chondroprotective conjugate.',
  },
  {
    name: '3-Component: Ibuprofen + Benzylamine + Salicylic Acid',
    molecules: [
      'CC(C)Cc1ccc(cc1)C(C)C(=O)O',  // Ibuprofen
      'NCc1ccccc1',                  // Benzylamine
      'O=C(O)c1ccccc1O',             // Salicylic Acid
    ],
    strategy: 'auto' as const,
    linker: 'amide',
    desc: 'Multi-step amide & ester condensation with high real-life yield.',
  },
  {
    name: '4-Fragment Conjugate: Aspirin + Glucosamine + Paracetamol + Caffeine',
    molecules: [
      'CC(=O)Oc1ccccc1C(=O)O',       // Aspirin
      'C(C1C(C(C(C(O1)O)N)O)O)O',    // Glucosamine
      'CC(=O)Nc1ccc(O)cc1',          // Paracetamol
      'Cn1cnc2c1c(=O)n(c(=O)n2C)C',  // Caffeine
    ],
    strategy: 'auto' as const,
    linker: 'peg2',
    desc: '4-molecule macromolecular hybrid combining 4 distinct pharmacophores.',
  },
  {
    name: '2-Drug Co-Drug: Benorilate (Aspirin + Paracetamol)',
    molecules: [
      'CC(=O)Oc1ccccc1C(=O)O',
      'CC(=O)Nc1ccc(O)cc1',
    ],
    strategy: 'auto' as const,
    linker: 'ester',
    desc: 'Classic clinical co-drug combining analgesic & anti-inflammatory actions.',
  },
];

const QUICK_FRAGMENTS = [
  { label: 'Aspirin', smiles: 'CC(=O)Oc1ccccc1C(=O)O' },
  { label: 'Paracetamol', smiles: 'CC(=O)Nc1ccc(O)cc1' },
  { label: 'Glucosamine', smiles: 'C(C1C(C(C(C(O1)O)N)O)O)O' },
  { label: 'Ibuprofen', smiles: 'CC(C)Cc1ccc(cc1)C(C)C(=O)O' },
  { label: 'Salicylic Acid', smiles: 'O=C(O)c1ccccc1O' },
  { label: 'Benzylamine', smiles: 'NCc1ccccc1' },
  { label: 'Caffeine', smiles: 'Cn1cnc2c1c(=O)n(c(=O)n2C)C' },
  { label: 'Benzene', smiles: 'c1ccccc1' },
];

export const MoleculeCombiner: React.FC<MoleculeCombinerProps> = ({
  onInspectInAnalyze,
  onSaveToCompare,
}) => {
  const [moleculeSlots, setMoleculeSlots] = useState<MoleculeSlot[]>([
    { id: 'mol-1', smiles: 'CC(=O)Oc1ccccc1C(=O)O' },
    { id: 'mol-2', smiles: 'C(C1C(C(C(C(O1)O)N)O)O)O' },
    { id: 'mol-3', smiles: 'CC(=O)Nc1ccc(O)cc1' },
  ]);

  const [strategy, setStrategy] = useState<'auto' | 'linker' | 'reaction'>('auto');
  const [linkerType, setLinkerType] = useState('peg2');
  const [customLinker, setCustomLinker] = useState('*CCOCCOCC*');
  const [onlyRealLife, setOnlyRealLife] = useState(true);

  const [linkers, setLinkers] = useState<LinkerInfo[]>([]);
  const [loading, setLoading] = useState(false);
  const [switchingOption, setSwitchingOption] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [multiResult, setMultiResult] = useState<MultiMoleculeCombineResponse | null>(null);
  const [activeOption, setActiveOption] = useState<CombinationOption | null>(null);
  const [activeProfile, setActiveProfile] = useState<MoleculeProfile | null>(null);

  const [copied, setCopied] = useState(false);
  const [savedSuccess, setSavedSuccess] = useState(false);

  useEffect(() => {
    fetchLinkers()
      .then((res) => setLinkers(res))
      .catch((err) => console.error('Failed to load linkers', err));
  }, []);

  const handleAddMolecule = () => {
    if (moleculeSlots.length >= 6) return;
    setMoleculeSlots((prev) => [
      ...prev,
      { id: `mol-${Date.now()}`, smiles: '' },
    ]);
  };

  const handleRemoveMolecule = (id: string) => {
    if (moleculeSlots.length <= 2) return;
    setMoleculeSlots((prev) => prev.filter((m) => m.id !== id));
  };

  const handleSmilesChange = (id: string, value: string) => {
    setMoleculeSlots((prev) =>
      prev.map((m) => (m.id === id ? { ...m, smiles: value } : m))
    );
  };

  const handleSynthesize = async () => {
    const validSmiles = moleculeSlots.map((m) => m.smiles.trim()).filter(Boolean);
    if (validSmiles.length < 2) {
      setError('Please provide at least 2 valid SMILES strings to combine.');
      return;
    }

    setLoading(true);
    setError(null);
    setCopied(false);
    setSavedSuccess(false);

    try {
      const data = await combineMultipleMolecules({
        smiles_list: validSmiles,
        strategy,
        linker_type: linkerType,
        only_real_life: onlyRealLife,
        max_options: 8,
        custom_linker: linkerType === 'custom' ? customLinker : null,
      });

      setMultiResult(data);
      setActiveOption(data.selected_option);
      setActiveProfile(data.selected_profile);
    } catch (err: any) {
      setError(err.response?.data?.detail || err.message || 'Multi-molecule synthesis failed');
    } finally {
      setLoading(false);
    }
  };

  const handleSelectOption = async (option: CombinationOption) => {
    if (activeOption?.option_id === option.option_id) return;
    setActiveOption(option);
    setSwitchingOption(true);
    setError(null);
    setCopied(false);
    setSavedSuccess(false);

    try {
      const profile = await analyzeMolecule(option.combined_smiles);
      profile.name = option.name;
      setActiveProfile(profile);
    } catch (err: any) {
      setError(err.response?.data?.detail || err.message || 'Failed to load 3D structure for selected option');
    } finally {
      setSwitchingOption(false);
    }
  };

  const handleApplyPreset = (preset: typeof PRESET_COMBINATIONS[0]) => {
    setMoleculeSlots(
      preset.molecules.map((smi, idx) => ({
        id: `preset-${Date.now()}-${idx}`,
        smiles: smi,
      }))
    );
    setStrategy(preset.strategy);
    setLinkerType(preset.linker);
    setError(null);
  };

  const handleCopySmiles = () => {
    if (activeOption) {
      navigator.clipboard.writeText(activeOption.combined_smiles);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  const handleSaveToCompare = () => {
    if (activeProfile && onSaveToCompare) {
      onSaveToCompare(activeProfile);
      setSavedSuccess(true);
      setTimeout(() => setSavedSuccess(false), 2500);
    }
  };

  const getFeasibilityPillClass = (score: number) => {
    if (score >= 75) return styles.feasibilityPillHigh;
    if (score >= 50) return styles.feasibilityPillMod;
    return styles.feasibilityPillLow;
  };

  const selectedLinkerObj = linkers.find((l) => l.id === linkerType);
  const nonEmptyCount = moleculeSlots.filter((m) => m.smiles.trim()).length;

  return (
    <div className={styles.container}>
      {/* Hero Header */}
      <div className={styles.heroHeader}>
        <h1>
          Multi-Molecule Combiner &amp;{' '}
          <span className={styles.textGradient}>Real-Life Feasibility Engine</span>
        </h1>
        <p className={styles.subtitle}>
          Combine 2 to 6 different molecules, evaluate which assemblies are chemically possible in real life
          (ranked by synthetic reaction feasibility, RDKit Synthetic Accessibility, and bond stability),
          choose your preferred synthesis pathway, and predict ToxCast toxicity, Delaney solubility,
          BindingDB target affinity, and QM9 dipole moment.
        </p>

        {/* Quick Multi-Molecule Presets */}
        <div className={styles.presetsBar}>
          <span className={styles.presetLabel}>
            <Sparkles size={14} /> Multi-Molecule Presets:
          </span>
          {PRESET_COMBINATIONS.map((preset, idx) => (
            <button
              key={idx}
              className={styles.presetChip}
              onClick={() => handleApplyPreset(preset)}
              title={preset.desc}
            >
              {preset.name}
            </button>
          ))}
        </div>
      </div>

      {/* Multi-Molecule Dynamic Studio */}
      <div className={styles.multiStudioLayout}>
        {/* Left: Dynamic List of Molecule Cards */}
        <div className={styles.moleculesListGrid}>
          {moleculeSlots.map((slot, idx) => (
            <div key={slot.id} className={styles.molCard}>
              <div className={styles.molCardHeader}>
                <h3>
                  <FlaskConical
                    size={18}
                    color={idx % 2 === 0 ? '#0ea5e9' : '#818cf8'}
                  />{' '}
                  Molecule {idx + 1}
                </h3>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  <span className={styles.badgeTag}>Fragment {idx + 1}</span>
                  {moleculeSlots.length > 2 && (
                    <button
                      className={styles.removeMolBtn}
                      onClick={() => handleRemoveMolecule(slot.id)}
                      title="Remove molecule"
                    >
                      <Trash2 size={14} />
                    </button>
                  )}
                </div>
              </div>

              <div className={styles.inputGroup}>
                <label>SMILES String</label>
                <input
                  type="text"
                  className={styles.smilesInput}
                  value={slot.smiles}
                  onChange={(e) => handleSmilesChange(slot.id, e.target.value)}
                  placeholder="Enter SMILES (e.g. CC(=O)Oc1ccccc1C(=O)O)"
                />
              </div>

              <div className={styles.inputGroup}>
                <label>Quick Select</label>
                <div className={styles.quickSelectChips}>
                  {QUICK_FRAGMENTS.map((f) => (
                    <button
                      key={f.label}
                      className={styles.chipBtn}
                      onClick={() => handleSmilesChange(slot.id, f.smiles)}
                    >
                      {f.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          ))}

          {moleculeSlots.length < 6 && (
            <button className={styles.addMolCard} onClick={handleAddMolecule}>
              <Plus size={28} />
              <span>Add Molecule ({moleculeSlots.length}/6)</span>
              <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', fontWeight: 400 }}>
                Combine 3, 4, 5, or 6 molecules
              </span>
            </button>
          )}
        </div>

        {/* Right: Synthesis Strategy & Real-Life Feasibility Controls */}
        <div className={styles.connectorCard}>
          <div className={styles.connectorHeader}>
            <div className={styles.iconPulseWrapper}>
              <GitMerge size={24} />
            </div>
            <h4>Synthesis &amp; Feasibility</h4>
          </div>

          <div className={styles.strategyTabs}>
            <button
              className={`${styles.strategyTab} ${strategy === 'auto' ? styles.strategyTabActive : ''}`}
              onClick={() => setStrategy('auto')}
            >
              Auto Smart
            </button>
            <button
              className={`${styles.strategyTab} ${strategy === 'reaction' ? styles.strategyTabActive : ''}`}
              onClick={() => setStrategy('reaction')}
            >
              Reactions Only
            </button>
            <button
              className={`${styles.strategyTab} ${strategy === 'linker' ? styles.strategyTabActive : ''}`}
              onClick={() => setStrategy('linker')}
            >
              Linker
            </button>
          </div>

          {(strategy === 'linker' || strategy === 'auto') && (
            <div className={styles.inputGroup}>
              <label>Preferred Linker (when needed)</label>
              <select
                className={styles.atomSelect}
                value={linkerType}
                onChange={(e) => setLinkerType(e.target.value)}
              >
                {linkers.map((l) => (
                  <option key={l.id} value={l.id}>
                    {l.name} [{l.formula}]
                  </option>
                ))}
                <option value="custom">Custom SMARTS (*...*)</option>
              </select>
            </div>
          )}

          {linkerType === 'custom' && strategy === 'linker' && (
            <div className={styles.inputGroup}>
              <label>Custom SMARTS (*A...B*)</label>
              <input
                type="text"
                className={styles.smilesInput}
                value={customLinker}
                onChange={(e) => setCustomLinker(e.target.value)}
                placeholder="*CCOCCOCC*"
              />
            </div>
          )}

          {selectedLinkerObj && strategy !== 'reaction' && (
            <div className={styles.linkerDetails}>
              <strong>{selectedLinkerObj.category}:</strong> {selectedLinkerObj.description}
            </div>
          )}

          {strategy === 'reaction' && (
            <div className={styles.linkerDetails}>
              <strong>Real-Life Reactions Only:</strong> Combines molecules strictly via verified organic reactions (Amide, Ester, Sulfonamide, Click Triazole, Urea, Mitsunobu Ether, Reductive Amination).
            </div>
          )}

          <label className={styles.toggleRow}>
            <input
              type="checkbox"
              checked={onlyRealLife}
              onChange={(e) => setOnlyRealLife(e.target.checked)}
            />
            <div>
              <strong>Prioritize Real-Life Possible (≥ 50%)</strong>
              <div style={{ fontSize: '0.73rem', color: 'var(--text-muted)', marginTop: '0.15rem' }}>
                Filters out unstable or unrealistic couplings when feasible wet-lab routes exist.
              </div>
            </div>
          </label>

          <button
            className={styles.synthesizeBtn}
            onClick={handleSynthesize}
            disabled={loading || nonEmptyCount < 2}
          >
            {loading ? (
              <>
                <Loader2 size={18} className="animate-spin" />
                Evaluating Pathways...
              </>
            ) : (
              <>
                <Sparkles size={18} />
                Combine &amp; Rank Options ({nonEmptyCount} Mols)
              </>
            )}
          </button>
        </div>
      </div>

      {error && <div className={styles.errorBanner}>{error}</div>}

      {/* Ranked Combination Options Selector */}
      {multiResult && (
        <div className={styles.optionsSection}>
          <div className={styles.optionsHeader}>
            <h3>
              <ShieldCheck size={20} color="#10b981" />
              Possible Combination Options ({multiResult.options.length} shown of {multiResult.total_found} found)
            </h3>
            <span className={styles.filterNoteBadge}>{multiResult.filter_note}</span>
          </div>

          <div className={styles.optionsGrid}>
            {multiResult.options.map((opt) => {
              const isSelected = activeOption?.option_id === opt.option_id;
              return (
                <button
                  key={opt.option_id}
                  className={`${styles.optionCard} ${isSelected ? styles.optionCardSelected : ''}`}
                  onClick={() => handleSelectOption(opt)}
                >
                  <div className={styles.optionTopRow}>
                    <span className={getFeasibilityPillClass(opt.feasibility_score)}>
                      {opt.feasibility_score}% Real-Life Possible
                    </span>
                    <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', fontWeight: 600 }}>
                      {opt.feasibility_tier.split('—')[0].trim()}
                    </span>
                  </div>

                  <div className={styles.optionPathway}>{opt.reaction_summary}</div>

                  <div className={styles.optionMetaStats}>
                    <span>Formula: <strong>{opt.formula}</strong></span>
                    <span>MW: <strong>{opt.molecular_weight} Da</strong></span>
                    <span>SA Score: <strong>{opt.sa_score}/10</strong></span>
                    <span>QED: <strong>{opt.qed}</strong></span>
                  </div>

                  <div className={styles.optionStepsList}>
                    {opt.steps.map((step) => (
                      <div key={step.step_number}>
                        <strong>Step {step.step_number}:</strong> {step.reaction_name} ({step.base_feasibility.toFixed(0)}%) —{' '}
                        <span style={{ color: 'var(--text-muted)' }}>{step.conditions}</span>
                      </div>
                    ))}
                  </div>

                  <div className={styles.optionRationale}>{opt.rationale}</div>

                  {opt.warnings.length > 0 && (
                    <div className={styles.optionWarning}>
                      <AlertTriangle size={13} style={{ display: 'inline', marginRight: '4px', verticalAlign: 'middle' }} />
                      {opt.warnings.join('; ')}
                    </div>
                  )}
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Selected Combined Molecule Results & Property Predictions */}
      {activeOption && activeProfile && (
        <div className={styles.resultSection}>
          <div className={styles.resultHeader}>
            <div className={styles.resultTitleGroup}>
              <div className={styles.resultTitle}>
                {activeOption.name}
                <span className={styles.reactionBadge}>
                  <Check size={14} /> {activeOption.feasibility_score}% {activeOption.feasibility_tier}
                </span>
              </div>
              <p className={styles.resultDescription}>
                <strong>Pathway:</strong> {activeOption.reaction_summary} ·{' '}
                <strong>Formula:</strong> {activeProfile.formula} ({activeProfile.molecular_weight} Da) ·{' '}
                <strong>SMILES:</strong> <code>{activeOption.combined_smiles}</code>
              </p>
            </div>

            <div className={styles.actionButtons}>
              <button className={styles.actionBtn} onClick={handleCopySmiles}>
                {copied ? <Check size={16} color="#10b981" /> : <Copy size={16} />}
                {copied ? 'SMILES Copied!' : 'Copy SMILES'}
              </button>

              {onSaveToCompare && (
                <button
                  className={`${styles.actionBtn} ${styles.actionBtnPrimary}`}
                  onClick={handleSaveToCompare}
                >
                  {savedSuccess ? <Check size={16} /> : <PlusCircle size={16} />}
                  {savedSuccess ? 'Added to Compare!' : 'Add to Compare Matrix'}
                </button>
              )}

              {onInspectInAnalyze && (
                <button
                  className={`${styles.actionBtn} ${styles.actionBtnPrimary}`}
                  onClick={() => onInspectInAnalyze(activeProfile)}
                >
                  <ExternalLink size={16} />
                  Inspect in 3D Workspace
                </button>
              )}
            </div>
          </div>

          {switchingOption ? (
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', padding: '3rem', gap: '0.75rem', color: 'var(--text-muted)' }}>
              <Loader2 size={24} className="animate-spin" />
              <span>Generating 3D conformer &amp; descriptors for selected option...</span>
            </div>
          ) : (
            <>
              {/* 3D Structure & Physicochemical Profile */}
              <div className={styles.analysisGrid}>
                <div className={styles.viewerWrapper}>
                  <MoleculeViewer3D
                    sdfBlock={activeProfile.structure_3d}
                    atoms={activeProfile.atoms}
                  />
                </div>
                <div>
                  <MolecularProfile molecule={activeProfile} />
                </div>
              </div>

              {/* Multi-Parent vs Combined Shift Matrix */}
              {multiResult && (
                <div className={styles.comparisonMatrixCard}>
                  <div className={styles.comparisonMatrixHeader}>
                    <h3>
                      <Scale size={18} color="#0ea5e9" /> Conjugation Shift Matrix: All {multiResult.parents.length} Parents vs Combined Hybrid
                    </h3>
                  </div>
                  <div className={styles.matrixTableWrapper}>
                    <table className={styles.matrixTable}>
                      <thead>
                        <tr>
                          <th>Chemical Property</th>
                          {multiResult.parents.map((p, i) => (
                            <th key={i}>
                              Mol {i + 1}: {p.name !== 'Name not available' ? p.name : p.formula}
                            </th>
                          ))}
                          <th className={styles.combinedColHeader}>Combined Hybrid</th>
                        </tr>
                      </thead>
                      <tbody>
                        <tr>
                          <td><strong>Formula</strong></td>
                          {multiResult.parents.map((p, i) => (
                            <td key={i}>{p.formula}</td>
                          ))}
                          <td className={styles.combinedColCell}>{activeProfile.formula}</td>
                        </tr>
                        <tr>
                          <td><strong>Molecular Weight (Da)</strong></td>
                          {multiResult.parents.map((p, i) => (
                            <td key={i}>{p.molecular_weight}</td>
                          ))}
                          <td className={styles.combinedColCell}>{activeProfile.molecular_weight} Da</td>
                        </tr>
                        <tr>
                          <td><strong>Lipophilicity (LogP)</strong></td>
                          {multiResult.parents.map((p, i) => (
                            <td key={i}>{p.logp}</td>
                          ))}
                          <td className={styles.combinedColCell}>{activeProfile.logp}</td>
                        </tr>
                        <tr>
                          <td><strong>Polar Surface Area (TPSA)</strong></td>
                          {multiResult.parents.map((p, i) => (
                            <td key={i}>{p.tpsa} &#197;&#178;</td>
                          ))}
                          <td className={styles.combinedColCell}>{activeProfile.tpsa} &#197;&#178;</td>
                        </tr>
                        <tr>
                          <td><strong>HBD / HBA</strong></td>
                          {multiResult.parents.map((p, i) => (
                            <td key={i}>{p.h_bond_donors} / {p.h_bond_acceptors}</td>
                          ))}
                          <td className={styles.combinedColCell}>
                            {activeProfile.h_bond_donors} / {activeProfile.h_bond_acceptors}
                          </td>
                        </tr>
                        <tr>
                          <td><strong>Rotatable Bonds / Rings</strong></td>
                          {multiResult.parents.map((p, i) => (
                            <td key={i}>{p.rotatable_bonds} / {p.ring_count}</td>
                          ))}
                          <td className={styles.combinedColCell}>
                            {activeProfile.rotatable_bonds} / {activeProfile.ring_count}
                          </td>
                        </tr>
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* AI Property Prediction Dashboard for Combined Molecule */}
              <div className={styles.propertiesWrapper}>
                <PropertyDashboard molecule={activeProfile} />
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
};

export default MoleculeCombiner;
