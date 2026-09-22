import React, { useEffect, useRef, useState } from 'react';
import $3Dmol from '3dmol';
import type { AtomInfo, BondInfo } from '../api';
import styles from './MoleculeViewer3D.module.css';
import { Maximize, RotateCcw, Search, Focus, Droplet, Share2 } from 'lucide-react';

interface MoleculeViewer3DProps {
  sdfBlock: string;
  atoms: AtomInfo[];
  bonds?: BondInfo[];
}

const MoleculeViewer3D: React.FC<MoleculeViewer3DProps> = ({ sdfBlock, atoms }) => {
  const viewerRef = useRef<HTMLDivElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const [viewer, setViewer] = useState<any>(null);
  const [hoveredAtom, setHoveredAtom] = useState<AtomInfo | null>(null);
  const [selectedAtom, setSelectedAtom] = useState<AtomInfo | null>(null);
  const [hoverPosition, setHoverPosition] = useState({ x: 0, y: 0 });
  const [displayMode, setDisplayMode] = useState<'stick' | 'sphere' | 'wireframe' | 'ballstick'>('stick');
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [autoRotate, setAutoRotate] = useState(true);

  useEffect(() => {
    if (!viewerRef.current) return;

    // Initialize 3Dmol viewer
    const v = $3Dmol.createViewer(viewerRef.current, {
      backgroundColor: 'transparent',
      id: 'molviewer',
    });
    setViewer(v);

    return () => {
      v.clear();
    };
  }, []);

  const updateStyle = (v: any) => {
    if (!v) return;
    const m = v.getModel();
    if (!m) return;
    
    if (displayMode === 'stick') {
      m.setStyle({}, { stick: { radius: 0.15, colorscheme: 'Jmol' } });
    } else if (displayMode === 'sphere') {
      m.setStyle({}, { sphere: { colorscheme: 'Jmol' } });
    } else if (displayMode === 'wireframe') {
      m.setStyle({}, { line: { colorscheme: 'Jmol' } });
    } else if (displayMode === 'ballstick') {
      m.setStyle({}, { stick: { radius: 0.1 }, sphere: { radius: 0.3, colorscheme: 'Jmol' } });
    }
    
    // Maintain selection highlight if any
    if (selectedAtom) {
      v.addStyle({serial: selectedAtom.index}, {sphere: {radius: 0.45, color: '#f59e0b', opacity: 0.8}}, false);
    }
    
    v.render();
  };

  useEffect(() => {
    if (!viewer || !sdfBlock) return;

    viewer.clear();
    const m = viewer.addModel(sdfBlock, 'sdf');

    updateStyle(viewer);

    // Add click/hover callbacks
    m.setHoverable({}, true, 
      function(atom: any, v: any) {
        // on hover enter
        const serial = atom.serial !== undefined ? atom.serial : atom.index;
        const match = atoms.find(a => a.index === serial);
        if (match) {
          setHoveredAtom(match);
          if (!selectedAtom || selectedAtom.index !== match.index) {
             v.addStyle({serial: serial}, {sphere: {radius: 0.4, color: 'cyan', opacity: 0.7}}, false);
             v.render();
          }
        }
      },
      function(_atom: any, v: any) {
        // on hover leave
        setHoveredAtom(null);
        v.removeAllLabels();
        updateStyle(v);
      }
    );
    
    m.setClickable({}, true, function(atom: any, v: any) {
      const serial = atom.serial !== undefined ? atom.serial : atom.index;
      const match = atoms.find(a => a.index === serial);
      if (match) {
        setSelectedAtom(match);
        updateStyle(v);
      }
    });

    viewer.zoomTo();
    
    // Auto rotation logic
    if (autoRotate) {
      viewer.spin(true);
    } else {
      viewer.spin(false);
    }
    
    viewer.render();
  }, [viewer, sdfBlock, displayMode, atoms, autoRotate]);

  // Re-apply styles if selectedAtom changes
  useEffect(() => {
    if (viewer) {
      updateStyle(viewer);
    }
  }, [selectedAtom]);

  useEffect(() => {
    const trackMouse = (e: MouseEvent) => {
      setHoverPosition({ x: e.clientX, y: e.clientY });
    };
    window.addEventListener('mousemove', trackMouse);
    return () => window.removeEventListener('mousemove', trackMouse);
  }, []);

  const handleInteraction = () => {
    if (autoRotate) {
      setAutoRotate(false);
    }
  };

  const toggleFullscreen = () => {
    if (!document.fullscreenElement && containerRef.current) {
      containerRef.current.requestFullscreen().catch(err => {
        console.error(`Error attempting to enable full-screen mode: ${err.message} (${err.name})`);
      });
    } else {
      document.exitFullscreen();
    }
  };

  useEffect(() => {
    const handleFullscreenChange = () => {
      setIsFullscreen(!!document.fullscreenElement);
      if (viewer) setTimeout(() => viewer.resize(), 100);
    };
    document.addEventListener('fullscreenchange', handleFullscreenChange);
    return () => document.removeEventListener('fullscreenchange', handleFullscreenChange);
  }, [viewer]);

  const resetCamera = () => {
    if (viewer) {
      viewer.zoomTo();
      viewer.render();
    }
  };

  return (
    <div className={`${styles.wrapper} ${isFullscreen ? styles.fullscreenWrapper : ''}`} ref={containerRef}>
      <div 
        className={styles.container} 
        onMouseDown={handleInteraction}
        onTouchStart={handleInteraction}
        onWheel={handleInteraction}
      >
        <div className={styles.toolbar}>
          <button title="Stick" className={displayMode === 'stick' ? styles.active : ''} onClick={() => setDisplayMode('stick')}>
            <Droplet size={16} /> Stick
          </button>
          <button title="Ball & Stick" className={displayMode === 'ballstick' ? styles.active : ''} onClick={() => setDisplayMode('ballstick')}>
            <Share2 size={16} /> Ball & Stick
          </button>
          <button title="Space Fill" className={displayMode === 'sphere' ? styles.active : ''} onClick={() => setDisplayMode('sphere')}>
            <Focus size={16} /> Space Fill
          </button>
          <button title="Wireframe" className={displayMode === 'wireframe' ? styles.active : ''} onClick={() => setDisplayMode('wireframe')}>
            <Search size={16} /> Wireframe
          </button>
          <div className={styles.toolbarDivider}></div>
          <button title="Reset Camera" onClick={resetCamera}>
            <RotateCcw size={16} />
          </button>
          <button title={autoRotate ? "Pause Rotation" : "Auto Rotate"} className={autoRotate ? styles.active : ''} onClick={() => setAutoRotate(!autoRotate)}>
            <RotateCcw size={16} />
          </button>
          <button title="Toggle Fullscreen" onClick={toggleFullscreen}>
            <Maximize size={16} />
          </button>
        </div>
        <div ref={viewerRef} className={styles.viewer}></div>
        
        {hoveredAtom && !selectedAtom && (
          <div className={styles.tooltip} style={{ top: hoverPosition.y + 15, left: hoverPosition.x + 15 }}>
            <div className={styles.ttHeader}>Atom {hoveredAtom.index}</div>
            <div className={styles.ttBody}>
              <div>Element: <strong>{hoveredAtom.element}</strong></div>
              <div>Hybridization: <strong>{hoveredAtom.hybridization}</strong></div>
              <div>Charge: <strong>{hoveredAtom.formal_charge}</strong></div>
              <div>Aromatic: <strong>{hoveredAtom.aromatic ? 'Yes' : 'No'}</strong></div>
              <div>Ring: <strong>{hoveredAtom.in_ring ? 'Yes' : 'No'}</strong></div>
            </div>
          </div>
        )}
      </div>

      {selectedAtom && (
        <div className={styles.sidePanel}>
          <div className={styles.spHeader}>
            <h3>SELECTED ATOM</h3>
            <button className={styles.clearBtn} onClick={() => setSelectedAtom(null)}>Clear Selection</button>
          </div>
          <div className={styles.spContent}>
            <div className={styles.atomHero}>
              <div className={styles.atomSymbol}>{selectedAtom.element}</div>
              <div className={styles.atomIndex}>Atom {selectedAtom.index}</div>
            </div>
            
            <div className={styles.spGrid}>
              <div className={styles.spRow}>
                <span className={styles.spLabel}>Element</span>
                <span className={styles.spValue}>{selectedAtom.element}</span>
              </div>
              <div className={styles.spRow}>
                <span className={styles.spLabel}>Atomic Number</span>
                <span className={styles.spValue}>{selectedAtom.atomic_number}</span>
              </div>
              <div className={styles.spRow}>
                <span className={styles.spLabel}>Hybridization</span>
                <span className={styles.spValue}>{selectedAtom.hybridization}</span>
              </div>
              <div className={styles.spRow}>
                <span className={styles.spLabel}>Formal Charge</span>
                <span className={styles.spValue}>{selectedAtom.formal_charge}</span>
              </div>
              <div className={styles.spRow}>
                <span className={styles.spLabel}>Aromatic</span>
                <span className={styles.spValue}>{selectedAtom.aromatic ? 'Yes' : 'No'}</span>
              </div>
              <div className={styles.spRow}>
                <span className={styles.spLabel}>Degree</span>
                <span className={styles.spValue}>{selectedAtom.degree}</span>
              </div>
              <div className={styles.spRow}>
                <span className={styles.spLabel}>Implicit H</span>
                <span className={styles.spValue}>{selectedAtom.implicit_h}</span>
              </div>
              <div className={styles.spRow}>
                <span className={styles.spLabel}>Ring Membership</span>
                <span className={styles.spValue}>{selectedAtom.in_ring ? 'Yes' : 'No'}</span>
              </div>
              <div className={styles.spRow}>
                <span className={styles.spLabel}>Neighbors (Indices)</span>
                <span className={styles.spValue}>{selectedAtom.neighbors.join(', ') || 'None'}</span>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default MoleculeViewer3D;
