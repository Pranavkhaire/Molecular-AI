import sys
from pathlib import Path

# Add project root to sys.path
sys.path.append(str(Path(__file__).parent.parent))

from inference import load_model, get_assay_names, predict_smiles

def test_inference():
    try:
        model, device = load_model()
        print(f"Model loaded on {device}")
        
        names = get_assay_names()
        print(f"Loaded {len(names)} assay names")
        
        test_cases = [
            ("Ethanol", "CCO"),
            ("Aspirin", "CC(=O)OC1=CC=CC=C1C(=O)O"),
            ("Caffeine", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"),
            ("Invalid", "INVALID_SMILES")
        ]
        
        for name, smiles in test_cases:
            print(f"\nTesting {name} ({smiles})")
            try:
                probs = predict_smiles(smiles, model, device)
                print(f"Success. Max prob: {probs.max():.4f}, Min prob: {probs.min():.4f}")
            except Exception as e:
                print(f"Failed expectedly/unexpectedly: {e}")
                
    except Exception as e:
        print(f"Setup failed: {e}")

if __name__ == "__main__":
    test_inference()
