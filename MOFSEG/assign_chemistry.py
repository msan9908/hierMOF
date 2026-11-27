from rdkit import Chem


FUNCTIONAL_GROUP_SMARTS = [

    # HIGH PRIORITY (charged, distinctive)
("carboxylate",        "[CX3](=O)[O-]"),
("carboxylate_H",      "[CX3](=O)[OX1H0-]"),
("carboxylic_acid",    "[CX3](=O)O"),
("carboxylic_acid_H",  "[CX3](=O)[OX2H1]"),
("formate",            "[H]C(=O)[O-]"),
("dicarboxylate",      "[CX3](=O)[O-].[CX3](=O)[O-]"),
("polycarboxylate", "([CX3](=O)[O-])([CX3](=O)[O-])"),



("nitro",              "[N+](=O)[O-]"),
("nitro_alt",          "[NX3](=O)(=O)[O-]"),
("nitroso",            "[NX2]=O"),
("nitrate",            "[O-][N+](=O)[O-]"),

("azide",              "N#[N+][N-]"),
("azide_alt",          "[N-]=[N+]=N"),
("azide_H",            "[H]N=[N+]=[N-]"),
("diazo",              "[N+]#N"),


("nitrile",            "[CX2]#N"),
("isocyanate",         "N=C=O"),
("isothiocyanate",     "N=C=S"),
("thiocyanate",        "SC#N"),
("thiocyanate_charged","[N-]C#S"),
("amide",              "[NX3][CX3](=O)"),
("amide_H",            "[NX3H][CX3](=O)"),
("imide",              "[NX3]([CX3]=O)[CX3]=O"),
("urea",               "NC(=O)N"),
("carbamate",          "OC(=O)N"),
("iminium_ylide", "[C-]=[N+]"),
("iminium", "[CX3]=[NX3+]"),
("azo", "N=N"),
("azide_charged", "N#[N+][N-2]"),



("ester",              "[CX3](=O)O[#6]"),
("aldehyde",           "[CX3H1](=O)"),
("ketone",             "[#6][CX3](=O)[#6]"),
("anhydride",          "[CX3](=O)O[CX3](=O)"),


("primary_amine",      "[NX3;H2][#6]"),
("secondary_amine",    "[NX3;H1]([#6])[#6]"),
("tertiary_amine",     "[NX3]([#6])([#6])[#6]"),
("ammonium",           "[NX4+]"),
("protonated_amine",   "[NX3+;H1,H2,H3]"),
("imine",              "[CX3]=[NX2H1]"),
("alcohol",            "[OX2][#6]"),
("alcohol_H",          "[OX2H][#6]"),
("phenol",             "[OX2][c]"),
("phenol_H",           "[OX2H][c]"),
("ether",              "[OD2]([#6])[#6]"),
("peroxide",           "OO"),

("phenol",             "[OX2][c]"),
("phenol_H",           "[OX2H][c]"),

("ether",              "[OD2]([#6])[#6]"),
("sulfonate",          "S(=O)(=O)[O-]"),
("sulfonic_acid",      "S(=O)(=O)O"),
("sulfonic_acid_H",    "S(=O)(=O)[OX2H1]"),
("sulfone",            "S(=O)(=O)[#6]"),
("sulfate_alt", "O=[S+3]([O-])([O-])[O-]"),

("sulfoxide",          "S(=O)[#6]"),
("thiolate",           "[S-]"),
("thiol",              "[SX2H]"),
("thioether",          "[SX2]([#6])[#6]"),

("phosphonate",        "P(=O)([O-])[O-]"),
("phosphonic_acid",    "P(=O)(O)O"),
("phosphate",          "P(=O)([O-])([O-])[O-]"),
("phosphate_H",        "P(=O)(O)([O-])"),
("phosphine_oxide",    "P(=O)[#6]"),
("phosphine",           "[PX3;H1,H2,H3]"),
("phosphine_aryl",      "[PX3]([c])[c]"),
("phosphine_alkyl",     "[PX3]([#6])[#6]"),
("phosphonium",         "[PX4+]"),
("phosphonium_H",       "[PX4+;H1,H2,H3,H4]"),
("phosphine_oxide",     "P(=O)([#6])([#6])"),
("phosphine_oxide_H",   "P(=O)([#6])([#6])[H]"),
("phosphinate",         "P(=O)([#6])[O-]"),
("phosphinic_acid",     "P(=O)([#6])O"),
("phosphinic_acid_H",   "P(=O)([#6])[OX2H1]"),
("phosphite",           "P([OX2])([OX2])[OX2]"),
("phosphonite",         "P([OX2])([#6])[#6]"),
("phosphine", "[PX3]"),
("bisphosphonate", "P(=O)([O-])C[#6]P(=O)([O-])"),
("phosphonate_mono", "P(=O)([O-])O"),
("phosphonate_di",   "P(=O)([O-])[O-]"),
("phosphonate_tri",  "P(=O)([O-])([O-])[O-]"),


("enone", "[CX3](=O)C=C"),

("aromatic_N",         "[n]"),
("pyrrolic_N",         "[nH]"),
("imidazole",          "n1cc[nH]c1"),
("pyrazine",           "n1ccnc(n1)"),
("pyridine",           "n1ccccc1"),
("triazine",           "n1cncnc1"),
("tetrazine",          "n1nnnn1"),
("pyrazole_ring", "n1nccc1"),       # pyrazole-like
("diazole_ring",  "[n]1[n][c][c][c]1"),
("azole_ring_generic", "[n]1[n,c][n,c][n,c]1"),
("heteroaryl_O",       "[o]"),
("heteroaryl_S",       "[s]"),
("poly_anion_carbon", "[C-]"),
("dianion_carbon", "[C-2]"),
("diazonium_like", "[N+]=[N+]="),
("oxonium",          "[O+]"),
("pyrylium_like",    "[O+]1=CC=CC=C1"),    # optional, more specific if needed
("oxonium_ring",     "[O+]=[C]"),   
("sulfonamide",      "S(=O)(=O)N"),
("sulfonimide",      "S(=O)(=O)N[S,P](=O)"),         # N linked to another sulfonyl/phosphoryl
("sulfinate",        "S(=O)[O-]"),                   # sulfinate anion (one =O and one O-)
("sulfonimidate",    "N=S(=O)[O-]"),  

("aryl_C",             "[c]"),
("alkyl_C",            "[CX4]"),
("alkenyl_C",          "[CX3]=[CX3]"),
("alkynyl_C",          "[CX2]#C"),
("halogen",            "[F,Cl,Br,I]"),


]



def compile_functional_group_patterns():
    pats = []
    for name, smarts in FUNCTIONAL_GROUP_SMARTS:
        m = Chem.MolFromSmarts(smarts)
        if m is not None:
            pats.append((name, m))
    return pats


FG_PATTERNS = compile_functional_group_patterns()

def infer_functional_groups_from_mol_direct(mol):
    """
    mol MUST be the same object used for SMARTS matching
    (typically mol_noH)
    """

    n = mol.GetNumAtoms()
    labels = [""] * n

    for name, patt in FG_PATTERNS:
        matches = mol.GetSubstructMatches(patt)
        for match in matches:
            for idx in match:
                if idx >= n:
                    continue   # SAFETY GUARD
                if labels[idx] == "":
                    labels[idx] = name

    # Fallback labeling (heavy atoms guaranteed)
    for i, atom in enumerate(mol.GetAtoms()):
        if labels[i]:
            continue
        sym = atom.GetSymbol()
        if atom.GetIsAromatic():
            labels[i] = f"aromatic_{sym}"
        else:
            labels[i] = sym

    return {i: labels[i] for i in range(n)}
