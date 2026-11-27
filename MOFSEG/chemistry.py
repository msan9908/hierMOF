"""RDKit molecule identity utilities shared by segmentation and model workflows."""

from rdkit import Chem


def canonical_smiles(smiles: str, *, remove_hs_after_unmapping: bool = False) -> str:
    """Canonical isomeric SMILES without atom maps, preserving formal charge."""
    mol = Chem.MolFromSmiles(smiles, sanitize=True)
    if mol is None:
        raise ValueError(f"Cannot canonicalize linker: {smiles}")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    if remove_hs_after_unmapping:
        mol = Chem.RemoveHs(mol)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def canonical_linker(smiles: str) -> str:
    """Linker key used by molecule-based encoder splits and novelty audits."""
    return canonical_smiles(smiles, remove_hs_after_unmapping=True)
