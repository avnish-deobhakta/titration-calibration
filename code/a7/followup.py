"""Exploratory: the a6 finding-by-finding comparison restricted to the follow-up steps (L1 to L2, L2 to L3).
Version a7. Runs findings.py (code a6) unchanged, with only the step list replaced. Follow-up findings are
not affected by how DDXPlus picks the initial evidence, so disagreements here are about the findings themselves.
Takes the same arguments as findings.py.
"""
import findings

findings.STEPS = [(1, 2), (2, 3)]

if __name__ == "__main__":
    findings.main()
