# Discrete Hasimoto Map for Protein

## Papers

### Paper 1

**Structural barriers of the discrete Hasimoto map applied to protein backbone geometry**

Determining the three-dimensional structure of a protein from its amino-acid sequence remains a fundamental problem in biophysics. The discrete Frenet geometry of the C$_\alpha$ backbone can be mapped, via a Hasimoto-type transform, onto a complex scalar field $\psi=\kappa\,e^{i\sum\tau}$ satisfying a discrete nonlinear Schr\"odinger equation (DNLS), whose soliton solutions reproduce observed secondary-structure motifs. Whether this mapping, which provides an elegant geometric description of folded states, can be extended to a predictive framework for protein folding remains an open question. We derive an exact closed-form decomposition of the DNLS effective potential $V_{\text{eff}}=V_{\text{re}}+iV_{\text{im}}$ in terms of curvature ratios and torsion angles, validating the result to machine precision across 856 non-redundant proteins. Our analysis identifies three structural barriers to forward prediction: (i)~$V_{\text{im}}$ encodes chirality via the odd symmetry of $\sin\tau$, accounting for ${\sim}31\%$ of the total information and implying a $2^N$ degeneracy if neglected; (ii)~$V_{\text{re}}$ is determined primarily (${\sim}95\%$) by local geometry, rendering it effectively sequence-agnostic; and (iii)~self-consistent field iterations fail to recover native structures (mean RMSD $= 13.1$ Å) even with hydrogen-bond terms, yielding torsion correlations indistinguishable from zero. Constructively, we demonstrate that the residual of the DNLS dispersion relation serves as a geometric order parameter for $\alpha$-helices (ROC AUC $= 0.72$), defining them as regions of maximal integrability. These findings establish that the Hasimoto map functions as a kinematic identity rather than a dynamical governing equation, presenting fundamental obstacles to its use as a predictive framework for protein folding.
```
@misc{wang2026structuralbarriersdiscretehasimoto,
      title={Structural barriers of the discrete Hasimoto map applied to protein backbone geometry}, 
      author={Yiquan Wang},
      year={2026},
      eprint={2602.13160},
      archivePrefix={arXiv},
      primaryClass={q-bio.BM},
      url={https://arxiv.org/abs/2602.13160}, 
}
```
### Paper 2

**Piecewise integrability of the discrete Hasimoto map for analytic prediction and design of helical peptides**

The representation of protein backbone geometry through the discrete nonlinear Schrödinger equation provides a theoretical connection between biological structure and integrable systems. Although the global application of this framework is constrained by chiral degeneracies and non-local interactions, we propose that helical peptides can be effectively modeled as piecewise integrable systems in which the discrete Hasimoto map remains applicable within specific geometric boundaries. We delineate these boundaries through an analytic characterization of the mapping $(\phi,\psi) \rightarrow (\kappa,\tau)$ between biochemical dihedral angles and Frenet frame parameters for a dataset of 50 helical peptide chains. We demonstrate that the transformation is information-preserving globally but ill-conditioned within the helical basin, characterized by a median Jacobian condition number of 31, which suggests that the loss of chiral information arises primarily from local coordinate compression rather than topological singularities. We define a local integrability error $E[n]$ derived from the discrete dispersion relation to show that deviations from integrability are driven predominantly by torsion non-uniformity, while curvature remains structurally rigid. This metric identifies integrable islands where the analytic dispersion relation predicts backbone coordinates with sub-angstrom accuracy, yielding a median root-mean-square deviation of 0.77 Å, and enables a segmentation strategy that isolates structural defects. We further indicate that the inverse design of peptide backbones is feasible within a quantitatively defined integrability zone where the design constraint reduces essentially to the control of torsion uniformity. These findings advance the Hasimoto formalism from a qualitative descriptor toward a precise quantitative framework for analyzing and designing local protein geometry within the limits of piecewise integrability.
```
@misc{wang2026piecewiseintegrabilitydiscretehasimoto,
      title={Piecewise integrability of the discrete Hasimoto map for analytic prediction and design of helical peptides}, 
      author={Yiquan Wang},
      year={2026},
      eprint={2602.16255},
      archivePrefix={arXiv},
      primaryClass={q-bio.BM},
      url={https://arxiv.org/abs/2602.16255}, 
}
```
## Repository Structure

```
├── core/                  # Shared mathematical library
│   ├── __init__.py
│   └── hasimoto_math.py   # Frenet geometry, Hasimoto transform, V_eff decomposition,
│                          # integrability error, 3D reconstruction, Kabsch RMSD
├── paper1/                # Code for Paper 1
│   ├── phase1_all.py      # Phase 1: large-scale analysis over 856 proteins
│   ├── phase2_forward.py  # Core utilities + forward prediction experiments
│   ├── phase3_fp.py       # Fingerprint analysis
│   ├── phase4_scf.py      # Self-consistent field iterations
│   ├── phase5_analytic.py # Analytic solution attempts
│   ├── phase5b_jacobian.py# Jacobian analysis
│   ├── phase6_pipeline.py # Unified analysis pipeline
│   ├── phase7_systematic.py # Systematic analysis across protein classes
│   ├── pipeline.py        # Single-protein analysis pipeline (5 tests)
│   ├── plot_figures.py    # Figure generation
│   ├── exp_vre_follows_fold.py # V_re follows fold experiment
│   ├── get_pdb.py         # PDB file download utility
│   ├── run_all.py         # Batch runner
│   ├── run_scf.py         # SCF runner
│   └── run_scf_hb.py      # SCF with hydrogen bonds runner
├── paper2/                # Code for Paper 2
│   ├── 00_core_math.py    # Core math (paper2-specific version)
│   ├── 01_build_peptides.py    # Ideal peptide construction
│   ├── 02_fetch_helical.py     # Helical peptide dataset retrieval
│   ├── 03_mapping_ramachandran.py # (φ,ψ)→(κ,τ) mapping analysis
│   ├── 04_mapping_analysis.py  # Jacobian and information analysis
│   ├── 05_integrability_short.py  # Integrability error analysis
│   ├── 06_integrability_scaling.py # Scaling behavior of E[n]
│   ├── 07_dispersion_solver.py # Dispersion relation solver
│   ├── 08_prediction_core3.py  # Core prediction (3 test peptides)
│   ├── 09_prediction_extended.py # Extended prediction (50 chains)
│   ├── 10_prediction_analysis.py # Prediction result analysis
│   ├── 11_inverse_design.py    # Inverse design experiments
│   ├── fig1_hasimoto_ramachandran.py # Figure 1
│   ├── fig2_integrability_profile.py # Figure 2
│   ├── fig3_prediction_boundary.py   # Figure 3
│   └── fig4_inverse_design.py        # Figure 4
└── README.md
```

## Datasets

The datasets are not included in this repository. To reproduce the results:

### Paper 1
- **856 non-redundant proteins**: obtained from the [PISCES](http://dunbrack.fccc.edu/pisces/) server with filters: sequence identity ≤ 25%, resolution ≤ 2.0 Å, chain length 40–300 residues, X-ray only.
- **PDB structures**: download from [RCSB PDB](https://www.rcsb.org/) using the `get_pdb.py` utility.
- **SCOP classification**: download `dir.cla.scope.2.08.txt` from [SCOPe](https://scop.berkeley.edu/).

### Paper 2
- **50 helical peptide chains**: selected from PDB with criteria: 20–50 residues, helical content > 85% (DSSP), resolution < 2.0 Å (X-ray) or NMR.
- **Core test peptides**: melittin (2MLT), magainin-2 (2MAG), LL-37 (2K6O).
- Download structures from [RCSB PDB](https://www.rcsb.org/) using `02_fetch_helical.py`.
