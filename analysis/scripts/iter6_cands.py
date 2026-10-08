"""Iteration 6 candidate families (registered into iter6_eval.CANDS). Every candidate is closed form; constants
are a-priori or set from resting windows only (never from task labels).

Combination rules for component z-scores (rest-standardised, larger = more departure / faster heart):
- stouffer:  sum z / sqrt(k)                       (the manuscript index)
- fisher:    sum -2 log(1 - Phi(z))                  (one-sided evidence; a component pointing the other way adds ~0)
- tippett:   max z                                   (strongest single piece of evidence)
- rect:      sum max(z, 0) / sqrt(k)                 (rectified Stouffer)
"""
from __future__ import annotations

import numpy as np
from scipy.special import log_ndtr

import iter6_eval as E

r2, r3 = np.sqrt(2), np.sqrt(3)


def ev(z):
    """-2 log upper-tail p of a standard normal z (Fisher evidence), finite and NaN-preserving."""
    z = np.asarray(z, float)
    return -2.0 * log_ndtr(-np.clip(z, -30, 30))


COMPONENTS = {
    "K": "pp0_ks", "D": "rg4_dist", "L": "pp8_rlevel", "S": "pp0_ks_signed", "Z": "pp0_z_loc", "P": "pp0_ks_pos",
    "N": "pp0_ks_neg", "Dh": "rg4h_dist", "Ds": "rg4s_dist", "D8": "rg8_dist", "Q": "pp0_rq50",
    "D2": "rg2_dist", "D3": "rg3_dist", "A": "pp0_ad", "K8": "pp8_ks", "Dp": "rgp4_dist",
}


def combo(rule: str, comps: list[str], w: list[float] | None = None):
    w = w or [1.0] * len(comps)

    def f(g):
        Z = [g(COMPONENTS[c]) for c in comps]
        if rule == "stouffer":
            return sum(wi * z for wi, z in zip(w, Z)) / np.sqrt(sum(wi * wi for wi in w))
        if rule == "fisher":
            return sum(wi * ev(z) for wi, z in zip(w, Z))
        if rule == "tippett":
            return np.max(np.vstack(Z), axis=0)
        if rule == "rect":
            return sum(wi * np.where(np.isfinite(z), np.maximum(z, 0), np.nan) for wi, z in zip(w, Z)) / \
                np.sqrt(sum(wi * wi for wi in w))
        raise ValueError(rule)
    return f


def register_all():
    for rule in ("stouffer", "fisher", "tippett", "rect"):
        for comps in (["K", "D", "L"], ["K", "D", "S"], ["K", "D", "Z"], ["K", "D", "P"], ["Dh", "K", "S"],
                      ["K", "Ds", "S"], ["K", "D", "S", "L"], ["P", "N", "D"], ["P", "N", "D", "S"]):
            E.register(f"{rule}:{'+'.join(comps)}", combo(rule, comps))
    # Fisher with the level evidence counted twice (half 'how far', half 'which direction')
    E.register("fisher:K+D+2S", combo("fisher", ["K", "D", "S"], [1, 1, 2]))
    E.register("fisher:K+D+1.5S", combo("fisher", ["K", "D", "S"], [1, 1, 1.5]))
    E.register("fisher:K+Dh+S", combo("fisher", ["K", "Dh", "S"]))
    # level weight sqrt(2) (half 'how far', half 'which direction') with component swaps
    for comps in (["K", "D", "S"], ["K", "Dh", "S"], ["K", "Ds", "S"], ["K", "D", "Z"], ["K", "D", "Q"],
                  ["K", "D8", "S"], ["P", "D", "S"], ["N", "D", "S"]):
        E.register(f"r2:{'+'.join(comps)}", combo("stouffer", comps, [1, 1, np.sqrt(2)]))
    for w in (1.5, 2.0, 3.0):
        E.register(f"w{w}:K+D+S", combo("stouffer", ["K", "D", "S"], [1, 1, w]))
    # rest-calibrated scaling (prefix "rs|": components divided by their held-out rest spread, LODO)
    for comps in (["K", "D", "S"], ["K", "D", "L"], ["K", "Dh", "S"], ["K", "D", "Z"], ["K", "D", "S", "L"],
                  ["K", "D8", "S"], ["K", "Ds", "S"]):
        E.register(f"rs|stouffer:{'+'.join(comps)}", combo("stouffer", comps))
    E.register("rs|r2:K+D+S", combo("stouffer", ["K", "D", "S"], [1, 1, np.sqrt(2)]))
    for comps in (["K", "D2", "S"], ["K", "D3", "S"], ["A", "D", "S"], ["K", "D2", "L"], ["K", "D3", "L"],
                  ["K8", "D", "S"], ["K", "D", "D2", "S"], ["K", "S"], ["D", "S"], ["D8", "S"], ["K", "Dp", "S"],
                  ["K", "D8", "D", "S"]):
        E.register(f"stouffer:{'+'.join(comps)}", combo("stouffer", comps))
        E.register(f"rs|stouffer:{'+'.join(comps)}", combo("stouffer", comps))
