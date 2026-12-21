Brenda's message:

Based on Hugo's spreadsheet of our electronic structure benchmarks for L11, the best molecules to run are re_m04 and pd_m07. I would start with re_m04 (the transition state between the reactants and first intermediate) because it has a slightly smaller max fragment size of 128 qubits. It has 15 fragments, so I would run those fragments first. If you can't do the biggest 128-qubit fragment, I would run the others. 

If we can go up to 136 qubits, we can do pd_m07. If not, next priorities should be re_m03 and re_m05, near the first transition state. 

---

Wayne's message:

The 5 most important points on the full reaction pathway are:

1. Reactants - step 0 of the re_m pathway
2. First Transition State - step 3 of the re_m pathway
3. Intermediate - step 8 of the re_m pathway and step 17 of the pd_m pathway; we have two identical points for the intermediate so we just need to pick one of them.
4. Second transition state - step 7 of the pd_m pathway.
5. Product - step 0 of the pd_m pathway

Folder Fragments-Overview contains four files: two for the absolute (hartree) and relative (kcal/mol) energies for both pathways and two that provide data from the fcidump files (e.g., norb, nelec, ms2, and nqubits). The energies were provided by whoever performed the Bootstrap Embedding calculations, so I assume they are correct.
