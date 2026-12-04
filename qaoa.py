"""QML exploration: fleet-level link assignment as a QUBO, solved with simulated QAOA.

N vessels each pick one of M links; links have limited capacity, so two vessels on the
same link share it (congestion penalty). Utilities are drawn from the OrbitLink simulator.
Exact statevector simulation in NumPy; no quantum hardware and no advantage claimed.
"""
import json, itertools, pickle
import numpy as np
from scipy.optimize import minimize


def build_instance(rng, S, n_ves, n_link):
    """Take n_ves vessels at a random time step, the same n_link link 'classes' (their top slots)."""
    V, T = S["valid"].shape[:2]
    u = np.zeros((n_ves, n_link))
    for i in range(n_ves):
        while True:
            v, t = rng.integers(V), rng.integers(T)
            if S["valid"][v, t, :n_link].all():
                break
        u[i] = S["y_stay"][v, t, :n_link]
    cong = rng.uniform(0.15, 0.45, n_link)       # utility lost by each of two vessels sharing a link
    return u, cong


def energies(u, cong, A):
    """Energy (to minimise) of every bitstring; x[i*M+j]=1 means vessel i uses link j."""
    N, M = u.shape; n = N * M
    X = ((np.arange(2 ** n)[:, None] >> np.arange(n)[None, :]) & 1).reshape(-1, N, M).astype(float)
    obj = -(X * u[None]).sum((1, 2))
    per_link = X.sum(1)
    obj += (cong[None] * per_link * (per_link - 1)).sum(1)          # pairwise congestion
    onehot = ((X.sum(2) - 1) ** 2).sum(1)
    feas = onehot == 0
    return obj + A * onehot, obj, feas


def qaoa_state(E, n, gammas, betas):
    psi = np.full(2 ** n, 2 ** (-n / 2), dtype=complex)
    for g, b in zip(gammas, betas):
        psi = psi * np.exp(-1j * g * E)
        psi = psi.reshape([2] * n)
        c, s = np.cos(b), -1j * np.sin(b)
        for q in range(n):                                           # RX mixer on every qubit
            psi = np.moveaxis(psi, q, 0)
            psi = np.stack([c * psi[0] + s * psi[1], s * psi[0] + c * psi[1]])
            psi = np.moveaxis(psi, 0, q)
        psi = psi.reshape(-1)
    return psi


def run_qaoa(E, n, p, rng, restarts=6):
    Es = (E - E.min()) / (E.max() - E.min())                         # scale energies to [0,1]
    f = lambda th: float((np.abs(qaoa_state(Es * 6, n, th[:p], th[p:])) ** 2 @ Es))
    best = None
    for _ in range(restarts):
        r = minimize(f, rng.uniform(0, 1.0, 2 * p), method="COBYLA", options=dict(maxiter=250))
        if best is None or r.fun < best.fun:
            best = r
    return np.abs(qaoa_state(Es * 6, n, best.x[:p], best.x[p:])) ** 2


def main():
    with open("data.pkl", "rb") as f:
        S = pickle.load(f)["splits"]["test_cold"]
    rng = np.random.default_rng(3)
    out = {}
    for (N, M), n_inst in [((3, 3), 20), ((4, 3), 10)]:
        n = N * M
        rows = {k: [] for k in ["greedy_ratio", "p_opt_uniform", "p_feas_uniform"]}
        for p in (1, 2, 3):
            rows[f"p{p}_popt"] = []; rows[f"p{p}_pfeas"] = []; rows[f"p{p}_ratio"] = []; rows[f"p{p}_best64"] = []
        for _ in range(n_inst):
            u, cong = build_instance(rng, S, N, M)
            E, obj, feas = energies(u, cong, A=2.0)
            opt = obj[feas].min(); worst = obj[feas].max()
            is_opt = feas & (obj <= opt + 1e-9)
            # classical greedy: vessels pick in turn the link with best marginal value
            cnt = np.zeros(M); val = 0.0
            for i in range(N):
                gain = u[i] - 2 * cong * cnt
                j = gain.argmax(); val += gain[j]; cnt[j] += 1
            rows["greedy_ratio"].append((-val - worst) / (opt - worst))
            rows["p_opt_uniform"].append(is_opt.mean()); rows["p_feas_uniform"].append(feas.mean())
            for p in (1, 2, 3):
                pr = run_qaoa(E, n, p, rng)
                rows[f"p{p}_popt"].append(pr[is_opt].sum()); rows[f"p{p}_pfeas"].append(pr[feas].sum())
                pf = pr * feas
                rows[f"p{p}_ratio"].append((((pf / pf.sum()) @ obj) - worst) / (opt - worst))
                # best feasible of 64 shots (expected hit rate of the optimum)
                rows[f"p{p}_best64"].append(1 - (1 - pr[is_opt].sum()) ** 64)
        out[f"{N}x{M}"] = dict(qubits=n, instances=n_inst, **{k: float(np.mean(v)) for k, v in rows.items()})
        print(f"{N}x{M}", json.dumps(out[f"{N}x{M}"], indent=None), flush=True)
    with open("qaoa_results.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
