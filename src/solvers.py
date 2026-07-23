"""Classical QUBO samplers used as solver-robustness axis.

All three are purely classical; no quantum-advantage claim is made. They are
faithful proxies for the sampling a quantum annealer performs and let us test
whether the penalty findings are solver-independent.
"""
from __future__ import annotations

from dwave.samplers import (SimulatedAnnealingSampler, SteepestDescentSampler,
                            TabuSampler)

_SA = SimulatedAnnealingSampler()
_TABU = TabuSampler()
_SD = SteepestDescentSampler()


def sample(bqm, solver: str, num_reads: int = 100, seed: int = 0):
    if solver == "SA":
        return _SA.sample(bqm, num_reads=num_reads, num_sweeps=1000, seed=seed)
    if solver == "Tabu":
        return _TABU.sample(bqm, num_reads=num_reads, seed=seed)
    if solver == "SD":
        # steepest descent is deterministic per start; randomize starts
        return _SD.sample(bqm, num_reads=num_reads, seed=seed)
    raise ValueError(f"unknown solver {solver}")


SOLVERS = ["SA", "Tabu", "SD"]
