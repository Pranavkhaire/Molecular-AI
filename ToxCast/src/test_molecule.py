import pandas as pd
from rdkit import Chem

# Load ToxCast
df = pd.read_csv("data/toxcast_data.csv")

print("================================")
print("       SMILES → MOLECULE")
print("================================")

# Take the first molecule
smiles = df["smiles"].iloc[0]

print("\nOriginal SMILES:")
print(smiles)

# Convert SMILES to RDKit molecule
mol = Chem.MolFromSmiles(smiles)

if mol is None:

    print("\n❌ Invalid SMILES")

else:

    print("\n✅ Molecule successfully created!")

    print("Number of atoms:", mol.GetNumAtoms())
    print("Number of bonds:", mol.GetNumBonds())

    print("\nAtoms:")

    for atom in mol.GetAtoms():
        print(
            atom.GetIdx(),
            "→",
            atom.GetSymbol(),
            "| Atomic number:",
            atom.GetAtomicNum()
        )