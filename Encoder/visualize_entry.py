from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D
import random


def visualize_entry(entry, size=(600, 400)):
    """
    Visualize molecule with:
    - motif groups colored
    - anchor atoms highlighted
    - atom indices labeled
    """

    mol = Chem.MolFromSmiles(entry["original_smiles"])
    if mol is None:
        raise ValueError("Invalid SMILES")

    # copy mol to allow annotations
    mol = Chem.Mol(mol)

    # ----------------------------
    # Build motif coloring
    # ----------------------------
    group_colors = {}
    atom_colors = {}

    for group_name, atoms in entry["groups"].items():
        color = (
            random.random(),
            random.random(),
            random.random()
        )

        for a in atoms:
            atom_colors[a] = color

    # ----------------------------
    # Anchor atoms
    # ----------------------------
    anchor_atoms = set()
    for atoms in entry["anchor_atoms"].values():
        anchor_atoms.update(atoms)

    # ----------------------------
    # Draw molecule
    # ----------------------------
    drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    opts = drawer.drawOptions()

    # label atoms with indices
    for i in range(mol.GetNumAtoms()):
        opts.atomLabels[i] = str(i)

    highlight_atoms = list(atom_colors.keys())
    highlight_atom_colors = atom_colors

    # anchor atoms = thick highlight
    highlight_radii = {
        a: 0.5 if a in anchor_atoms else 0.3
        for a in highlight_atoms
    }

    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        highlightAtoms=highlight_atoms,
        highlightAtomColors=highlight_atom_colors,
        highlightAtomRadii=highlight_radii,
    )

    drawer.FinishDrawing()

    png = drawer.GetDrawingText()

    return png

def visualize_dataset(entries, n=5):
    for i in range(min(n, len(entries))):
        png = visualize_entry(entries[i])

        with open(f"mol_{i}.png", "wb") as f:
            f.write(png)

        print(f"Saved mol_{i}.png")

def visualize_builder(builder, entry):
    moldata = builder.build(entry)

    print("Motif instances:")
    for k, v in moldata.motif_instances.items():
        print(k, v["type"], v["atoms"])

    return visualize_entry(entry)