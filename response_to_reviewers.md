# Detailed Point-by-Point Response to the Reviewers

**Manuscript Reference:** QST-105861  
**Original Title:** One Constant Is Enough: A Normalized, Solver-Agnostic Penalty Rule for Inequality Constraints in QUBO, with Transfer to QAOA  
**Revised Title:** A Representation-Invariant, Normalized Penalty Calibration Rule for Inequality Constraints in QUBO with Transfer to QAOA  
*Authors:** R. G. Bahumanya, M. Gopalakrishna, Tribikram Gupta  
**Journal:** Quantum Science and Technology (IOP Publishing)

---

We sincerely thank both Referees for their exceptionally thorough, constructive, and scientifically insightful assessments of our manuscript. In response to their guidance, we have carried out a comprehensive scientific reconstruction of the work rather than an incremental revision. Specifically, we have:

1. **Derived and implemented a joint representation-invariant normalization** $\tilde{h}_k(x) = \frac{b_k - a_k^\top x}{s(a_k, b_k)}$ with row scale $s(a_k, b_k) = \|a_k\|_\infty = \max_i |a_{k,i}|$ and proved mathematically that the resulting QUBO energy spectrum, minimizers, and recommended penalty multiplier $\hat{\rho}$ are strictly invariant under arbitrary positive row rescalings $a_k, b_k\mapsto t_k a_k, t_k b_k$ and objective rescalings $c \mapsto \alpha c$ (resolving Reviewer 1 Major Comment 1 and Reviewer 2 Major Comments 2 & 3).
2. **Conducted hierarchical multi-seed uncertainty analyses** that separate solver-sampling randomness from true instance-to-instance variation, and reframed the findings around broad **near-optimal operating bands** (resolving Reviewer 1 Major Comment 2 & Minor Comment 4).
3. **Characterized the joint (\rho, \kappa) two-parameter landscape** and corrected the mathematical derivation in Section 4.3 and Appendix A regarding the behavior of the unbalanced well minimum $h^\star = 1/(2\kappa) \to \infty$ (resolving Reviewer 1 Major Comments 3 & 4 and Reviewer 2 Comment 4).
4. **Added new covering problem families** (Weighted Set Cover with heterogeneous set costs and Minimum Vertex Cover on random graphs) and audited the out-of-sample held-out validation using a strict frozen-training protocol (resolving Reviewer 1 Major Comments 5 & 6 and Reviewer 2 Comment 5).
5. **Highlighted the problem-structure-dependent encoding prescription** as a primary contribution: unbalanced penalization is strongly superior for packing inequalities (improving expected approximation ratios by $\sim 0.39$--$0.40$ points; Cliff's $\vardelta = 1.00$), while slack encoding is strongly superior for covering inequalities.
6. **Repaired the public computational pipeline and schema consistency**, expanded the annealing spectral-gap calculations from 19 to 101 points with a grid-convergence check, and qualified resource metrics as logical interactions versus transpiled physical gates (resolving Reviewer 1 Major Comments 7, 11, 12, 13 and Reviewer 2 Comment 7).
7. **Revised the title, abstract, and manuscript prose throughout** to replace categorical universality claims with calibrated, scientifically grounded conclusions.

[Complete Point-by-Point Responses included for all 13 Major Concerns, 8 Minor Concerns of Referee 1, and all 8 Comments of Referee 2]
