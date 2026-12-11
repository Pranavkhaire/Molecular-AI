import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from integrated_app.adapters import ToxCastAdapter, DelaneyAdapter, BindingDBAdapter, QM9Adapter
from integrated_app.utils import validate_smiles

smiles_list = ["CCO", "CC(=O)OC1=CC=CC=C1C(=O)O", "C1=CC=C(C=C1)O"]
target_seq = "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"

print("--- Testing ToxCast ---")
try:
    toxcast = ToxCastAdapter()
    for s in smiles_list:
        mol, canonical = validate_smiles(s)
        res = toxcast.predict(canonical)
        print(f"{s}: top 2 assays -> {res[:2]}")
    print("ToxCast OK")
except Exception as e:
    print(f"ToxCast FAILED: {e}")

print("\n--- Testing Delaney ---")
try:
    delaney = DelaneyAdapter()
    for s in smiles_list:
        mol, canonical = validate_smiles(s)
        res = delaney.predict(canonical)
        print(f"{s}: {res}")
    print("Delaney OK")
except Exception as e:
    print(f"Delaney FAILED: {e}")

print("\n--- Testing BindingDB (IC50) ---")
try:
    binding = BindingDBAdapter("IC50")
    for s in smiles_list:
        mol, canonical = validate_smiles(s)
        res = binding.predict(canonical, target_seq)
        print(f"{s}: {res}")
    print("BindingDB OK")
except Exception as e:
    print(f"BindingDB FAILED: {e}")

print("\n--- Testing QM9 ---")
try:
    qm9 = QM9Adapter()
    for s in smiles_list:
        mol, canonical = validate_smiles(s)
        res = qm9.predict(canonical)
        print(f"{s}: {res}")
    print("QM9 OK")
except Exception as e:
    print(f"QM9 FAILED: {e}")

print("\n--- Testing Molecular Combiner & Conjugate Property Prediction ---")
try:
    from backend.services.combiner import combine_molecules
    # Combine Aspirin + Paracetamol
    comb = combine_molecules("CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Nc1ccc(O)cc1", strategy="auto")
    print(f"Combined Molecule: {comb['name']}")
    print(f"Reaction: {comb['reaction_name']}")
    print(f"SMILES: {comb['combined_smiles']}")
    print(f"Formula: {comb['profile']['formula']} | MW: {comb['profile']['molecular_weight']}")
    
    # Predict Delaney
    delaney_res = delaney.predict(comb["combined_smiles"])
    print(f"Combined Delaney: LogS={delaney_res['logS']:.4f}")
    
    # Predict QM9
    qm9_res = qm9.predict(comb["combined_smiles"])
    print(f"Combined QM9 Dipole: {qm9_res['Dipole Moment']:.4f} Debye")
    
    # Predict BindingDB
    binding_res = binding.predict(comb["combined_smiles"], target_seq)
    print(f"Combined BindingDB IC50: pIC50={binding_res['p_score']}")
    
    # Predict ToxCast
    tox_res = toxcast.predict(comb["combined_smiles"])
    print(f"Combined ToxCast top assay: {tox_res[0]}")
    
    print("Molecular Combiner & Predictions OK!")
except Exception as e:
    print(f"Molecular Combiner FAILED: {e}")

