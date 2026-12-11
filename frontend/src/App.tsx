import { useState, useEffect } from 'react';
import styles from './App.module.css';
import { analyzeMolecule } from './api';
import type { MoleculeProfile } from './api';
import MoleculeViewer3D from './components/MoleculeViewer3D';
import { PropertyDashboard } from './components/PropertyDashboard';
import ComparisonGrid from './components/ComparisonGrid';
import { MolecularProfile } from './components/MolecularProfile';
import { ChemistryBackground } from './components/ChemistryBackground';
import { MoleculeCombiner } from './components/MoleculeCombiner';
import { Beaker, Search, Loader2 } from 'lucide-react';

function App() {
  const [smilesInput, setSmilesInput] = useState('CC(=O)OC1=CC=CC=C1C(=O)O');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  
  const [currentMolecule, setCurrentMolecule] = useState<MoleculeProfile | null>(null);
  const [savedMolecules, setSavedMolecules] = useState<MoleculeProfile[]>([]);
  const [view, setView] = useState<'analyze' | 'compare' | 'combine'>('analyze');


  // Pre-load aspirin for the landing page visual
  const [demoMol, setDemoMol] = useState<MoleculeProfile | null>(null);

  useEffect(() => {
    // Silently load Aspirin as the demo molecule on first load
    analyzeMolecule('CC(=O)OC1=CC=CC=C1C(=O)O')
      .then(res => setDemoMol(res))
      .catch(err => console.error("Failed to load demo mol", err));
  }, []);

  const handleAnalyze = async () => {
    if (!smilesInput) return;
    setLoading(true);
    setError(null);
    try {
      const profile = await analyzeMolecule(smilesInput);
      setCurrentMolecule(profile);
      setView('analyze');
      
      setSavedMolecules(prev => {
        if (!prev.find(m => m.canonical_smiles === profile.canonical_smiles)) {
          return [...prev, profile];
        }
        return prev;
      });
      
    } catch (err: any) {
      setError(err.response?.data?.detail || err.message || 'Failed to analyze molecule');
    } finally {
      setLoading(false);
    }
  };

  return (
    <>
      <ChemistryBackground />
      
      <div className={styles.appWrapper}>
        <header className={styles.header}>
          <div className={styles.headerInner}>
            <div className={styles.logo}>
              <Beaker size={28} color="#0ea5e9" />
              <span>Molecular AI</span>
            </div>
            <nav className={styles.nav}>
              <button 
                className={`${styles.navItem} ${view === 'analyze' ? styles.navItemActive : ''}`}
                onClick={() => setView('analyze')}
              >
                Analyze
              </button>
              <button 
                className={`${styles.navItem} ${view === 'combine' ? styles.navItemActive : ''}`}
                onClick={() => setView('combine')}
              >
                Combine &amp; Synthesize
              </button>
              <button 
                className={`${styles.navItem} ${view === 'compare' ? styles.navItemActive : ''}`}
                onClick={() => setView('compare')}
              >
                Compare ({savedMolecules.length})
              </button>
            </nav>
          </div>
        </header>

        <main className={styles.main}>
          {view === 'combine' ? (
            <MoleculeCombiner 
              onInspectInAnalyze={(mol) => {
                setCurrentMolecule(mol);
                setSmilesInput(mol.smiles);
                setView('analyze');
              }}
              onSaveToCompare={(mol) => {
                setSavedMolecules(prev => {
                  if (!prev.find(m => m.canonical_smiles === mol.canonical_smiles)) {
                    return [...prev, mol];
                  }
                  return prev;
                });
              }}
            />
          ) : view === 'analyze' ? (

            <>
              {!currentMolecule ? (
                <div className={styles.landingGrid}>
                  <div className={styles.heroContent}>
                    <h1 className={styles.heroTitle}>
                      Understand Molecules.<br />
                      <span className={styles.textGradient}>Predict Their Properties.</span>
                    </h1>
                    <p className={styles.heroSubtitle}>
                      An interactive computational chemistry platform powered by Graph Neural Networks.
                    </p>
                    
                    <div className={styles.searchBox}>
                      <input 
                        type="text" 
                        className={styles.searchInput}
                        placeholder="Enter SMILES string (e.g. CCO)"
                        value={smilesInput}
                        onChange={e => setSmilesInput(e.target.value)}
                        onKeyDown={e => e.key === 'Enter' && handleAnalyze()}
                      />
                      <button className={styles.searchBtn} onClick={handleAnalyze} disabled={loading || !smilesInput}>
                        {loading ? <Loader2 className="animate-spin" size={20} /> : <Search size={20} />}
                        Analyze
                      </button>
                    </div>
                    {error && <div className={styles.errorBox}>{error}</div>}
                  </div>
                  
                  <div className={styles.heroVisual}>
                    {demoMol ? (
                      <div className={styles.demoViewerWrapper}>
                        <MoleculeViewer3D 
                          sdfBlock={demoMol.structure_3d} 
                          atoms={demoMol.atoms} 
                        />
                      </div>
                    ) : (
                      <div className={styles.visualPlaceholder}>
                        <Loader2 className="animate-spin" size={32} color="#94a3b8" />
                        <p>Initializing Chemical Environment...</p>
                      </div>
                    )}
                  </div>
                </div>
              ) : (
                <div className={styles.dashboardContainer}>
                  <div className={styles.dashboardTop}>
                    <div className={styles.searchBoxInline}>
                      <input 
                        type="text" 
                        className={styles.searchInput}
                        value={smilesInput}
                        onChange={e => setSmilesInput(e.target.value)}
                        onKeyDown={e => e.key === 'Enter' && handleAnalyze()}
                      />
                      <button className={styles.searchBtn} onClick={handleAnalyze} disabled={loading}>
                        {loading ? <Loader2 className="animate-spin" size={18} /> : 'Analyze'}
                      </button>
                    </div>
                    {error && <div className={styles.errorBoxInline}>{error}</div>}
                  </div>

                  <div className={styles.analysisGrid}>
                    <div className={styles.viewerSection}>
                      <MoleculeViewer3D 
                        sdfBlock={currentMolecule.structure_3d} 
                        atoms={currentMolecule.atoms}
                      />
                    </div>
                    <div className={styles.profileSection}>
                      <MolecularProfile molecule={currentMolecule} />
                    </div>
                  </div>

                  <div className={styles.predictionSection}>
                    <PropertyDashboard molecule={currentMolecule} />
                  </div>
                </div>
              )}
            </>
          ) : (
            <ComparisonGrid 
              molecules={savedMolecules} 
              onRemove={(smiles) => setSavedMolecules(prev => prev.filter(m => m.canonical_smiles !== smiles))} 
            />
          )}
        </main>
        
        <footer className={styles.footer}>
          <div className={styles.footerContent}>
            <div className={styles.footerBrand}>Molecular AI</div>
            <div className={styles.footerText}>Graph Neural Network Based Molecular Property Analysis</div>
            <div className={styles.footerModels}>Models: ToxCast · Delaney · BindingDB · QM9</div>
          </div>
        </footer>
      </div>
    </>
  );
}

export default App;
