"""Worker for running experiments in parallel (see experiments.ipynb).

This lives in a module, not the notebook, because on Windows worker processes
are started fresh and can only find functions they can import.
"""

import time

from sis.geometry import container_side
from sis.score import puzzle_score
from sis.validate import is_valid
from sis.optimize import init_random, anneal, lbfgs


def record(n, init_method, method, rep, sq, seconds, lam=None, T=None, cooling=None, compaction=None):
    """formats experiment results into a dict to allow nice parsing into df"""
    return {
        'N': n, 'init': init_method, 'method': method, 'lam': lam,
        'T': T, 'cooling': cooling, 'compaction': compaction, 'rep': rep,
        'L': container_side(sq), 'S': puzzle_score(n, sq),
        'time': seconds, 'valid': bool(is_valid(n, sq)),
    }


def run_job(n, init_func, init_method, rep, cfg):
    """
    takes every method/setting for one (N, initialization, replicate); returns its result
    as rows to be added into a latex table or dataframe..

    cfg holds the notebook's global parameters (lams, SA_schedules, compactions,
    seed, T_method, perturbance, rounds, fixed, compact_steps_per_square, compact_step).

    """
    rows = []
    init = init_func(n, seed=cfg['seed'] + rep) if init_func is init_random else init_func(n)

    # L-BFGS, once per lambda (doesn't depend on SA settings, so reuse it for the hybrid)
    #  like memoization, in a sense...no need to redo work
    lbfgs_runs = {}  # lam -> (sq_opt, seconds)

    # for each lambda (for lbfgs)
    for lam in cfg['lams']:

        t0 = time.perf_counter()
        sq, sq_opt, L_opt, losses = lbfgs(sq=init, n=n, lam=lam)
        lbfgs_runs[lam] = (sq_opt, time.perf_counter() - t0)
        rows.append(record(n, init_method, 'L-BFGS', rep, sq_opt, lbfgs_runs[lam][1], lam=lam))

    # for each (T, cooling) tuple...
    for T, cooling in cfg['SA_schedules']:

        # and for each compaction type (i.e., rotation step method)
        for compaction in cfg['compactions']:
            sa_kwargs = dict(
                T=T,
                T_method=cfg['T_method'],
                cooling=cooling,
                perturbance=cfg['perturbance'],
                rounds=cfg['rounds'],
                seed=None,  # we want some randomness here for stats (fresh entropy per process)
                fixed=cfg['fixed'],
                rotation=compaction,
                steps=cfg['compact_steps_per_square'] * n,
                step=cfg['compact_step'],
            )
            cond = dict(T=T, cooling=cooling, compaction=compaction)

            # simulated annealing
            t0 = time.perf_counter()
            results = anneal(n, init, **sa_kwargs)
            rows.append(record(n, init_method, 'SA', rep, results.solution, time.perf_counter() - t0, **cond))

            # hybrid: L-BFGS -> SA, starting from each lambda's L-BFGS result
            for lam, (sq_opt, t_lbfgs) in lbfgs_runs.items():
                t0 = time.perf_counter()
                results = anneal(n, sq_opt, **sa_kwargs)
                # hybrid run time includes the L-BFGS stage it started from
                rows.append(record(n, init_method, 'L-BFGS+SA', rep, results.solution,
                                   t_lbfgs + time.perf_counter() - t0, lam=lam, **cond))
    return rows
