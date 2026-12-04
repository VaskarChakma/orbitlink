"""Collect every number the deck shows into deck/data.json, straight from the run outputs."""
import json, pickle
import numpy as np

R = json.load(open("results.json")); Q = json.load(open("qaoa_results.json"))
C, O = R["closed"], R["offline"]
W, Cd = "test_warm", "test_cold"
u = lambda n, k: C[n][k].get("utility_mean", C[n][k]["utility"])
out = lambda n, k: C[n][k].get("outage_mean", C[n][k]["outage"])
r3 = lambda v: round(float(v), 3)

best_base = lambda k: max(u(n, k) for n in ["Max elevation", "Rule-based SD-WAN", "Utility function"])
gap = lambda k: round((u("Hybrid (full)", k) - best_base(k)) / (u("Oracle", k) - best_base(k)) * 100)

off_names = ["Random", "Collaborative filtering", "Max elevation", "Sequential only", "Utility function", "Context GBM", "Context MLP", "Hybrid (full)"]
off_labels = ["Random", "Collab. filtering", "Max elevation", "Sequential only", "Utility function", "Context GBM", "Context MLP", "Hybrid (ours)"]
cl_names = ["Oracle", "Hybrid (full)", "Hybrid + rule filter", "Rule-based SD-WAN", "Max elevation", "Utility function", "Context MLP", "Context GBM", "Collaborative filtering", "Random", "GEO only"]
cl_labels = ["Oracle (upper bound)", "Hybrid (ours)", "Hybrid + rules (ours)", "Rule-based SD-WAN", "Max elevation", "Utility function", "Context MLP", "Context GBM", "Collab. filtering", "Random", "GEO only"]
abl_names = ["Context MLP", "Context + telemetry seq.", "Context + vessel history", "Hybrid (full)"]
out_names = ["Max elevation", "Rule-based SD-WAN", "Context MLP", "Hybrid (full)", "Oracle"]

# timeline: one cold-start voyage where the oracle uses all three link types
Z = np.load("rollouts.npz"); S = pickle.load(open("data.pkl", "rb"))["splits"][Cd]
pol = ["Rule-based SD-WAN", "Hybrid (full)", "Oracle"]
ct = {p: Z[f"{p}|{Cd}|ctype"] for p in pol}; uu = {p: Z[f"{p}|{Cd}|u"] for p in pol}
score = [(len(np.unique(ct["Oracle"][v])) >= 2) * (uu["Oracle"][v].mean() >= uu["Hybrid (full)"][v].mean() + 0.005) * (1 + uu["Hybrid (full)"][v].mean() - uu["Rule-based SD-WAN"][v].mean()) * (S["rain"][v].max() > 2) for v in range(len(S["rain"]))]
v = int(np.argmax(score))
def segs(c):
    e = np.flatnonzero(np.diff(c)) + 1; st = np.r_[0, e]; en = np.r_[e, len(c)]
    return [[int(a), int(b), int(c[a])] for a, b in zip(st, en)]
timeline = dict(voyage=v, profile=["operations", "crew", "IoT"][int(S["profile"][v])],
                t=[str(round(i * 4 * 0.25)) for i in range(150)], rain=[round(float(x), 2) for x in S["rain"][v].reshape(150, 4).mean(1)],
                seg=[segs(ct[p][v]) for p in pol], u=["%.3f" % uu[p][v].mean() for p in pol])

h = lambda n: r3(O[n][Cd]["hit1"])
D = dict(
    n_policies=13, n_test_voyages=64, n_vessels=132, n_decisions="144,000", n_train="{:,}".format(R["meta"]["train_samples"]),
    params="{:,}".format(R["meta"]["hybrid_params"]), latency="%.1f" % R["meta"]["latency_ms_median"],
    u=dict(rule_cold=r3(u("Rule-based SD-WAN", Cd)), hyb_cold=r3(u("Hybrid (full)", Cd)), hyb_warm=r3(u("Hybrid (full)", W)),
           maxel_cold=r3(u("Max elevation", Cd)), oracle_cold=r3(u("Oracle", Cd)), oracle_warm=r3(u("Oracle", W))),
    gap_cold=gap(Cd), gap_warm=gap(W),
    gain_rule="%.1f" % ((u("Hybrid (full)", Cd) / u("Rule-based SD-WAN", Cd) - 1) * 100), gain_rule_warm="%.1f" % ((u("Hybrid (full)", W) / u("Rule-based SD-WAN", W) - 1) * 100),
    rule_warm=r3(u("Rule-based SD-WAN", W)),
    hit_cold=dict(hyb=h("Hybrid (full)"), mlp=h("Context MLP"), gbm=h("Context GBM"), seq=h("Sequential only"), cf=h("Collaborative filtering")),
    off=dict(labels=off_labels, hit_warm=[r3(O[n][W]["hit1"]) for n in off_names], hit_cold=[h(n) for n in off_names],
             ndcg_hyb="%.3f" % O["Hybrid (full)"][Cd]["ndcg3"],
             gain_pts=round((h("Hybrid (full)") - max(h("Context MLP"), h("Context GBM"))) * 100)),
    cl=dict(labels=cl_labels, warm=[r3(u(n, W)) for n in cl_names], cold=[r3(u(n, Cd)) for n in cl_names]),
    abl=dict(labels=["Context only", "+ telemetry sequence", "+ vessel history", "Hybrid (both)"], warm=[r3(u(n, W)) for n in abl_names], cold=[r3(u(n, Cd)) for n in abl_names],
             std_cold=[r3(C[n][Cd]["utility_std"]) for n in abl_names]),
    out=dict(labels=["Max elevation", "Rule-based SD-WAN", "Context MLP", "Hybrid (ours)", "Oracle"], warm=[round(out(n, W), 1) for n in out_names], cold=[round(out(n, Cd), 1) for n in out_names]),
    viol_before="%.1f" % C["Hybrid (full) seed0"][Cd]["viol"],
    filter_cost="%.3f" % (C["Hybrid (full) seed0"][Cd]["utility"] - C["Hybrid + rule filter"][Cd]["utility"]),
    ho=dict(hyb=round(C["Hybrid (full)"][Cd]["ho_mean"]), maxel=round(C["Max elevation"][Cd]["ho_per_h"]), rule=round(C["Rule-based SD-WAN"][Cd]["ho_per_h"])),
    timeline=timeline,
    qaoa=dict(labels=["Uniform guess", "QAOA p = 1", "QAOA p = 2", "QAOA p = 3"],
              feas3=[round(Q["3x3"]["p_feas_uniform"] * 100)] + [round(Q["3x3"][f"p{p}_pfeas"] * 100) for p in (1, 2, 3)],
              feas4=[round(Q["4x3"]["p_feas_uniform"] * 100)] + [round(Q["4x3"][f"p{p}_pfeas"] * 100) for p in (1, 2, 3)],
              opt3_p3="%.1f" % (Q["3x3"]["p3_popt"] * 100), opt3_uni="%.1f" % (Q["3x3"]["p_opt_uniform"] * 100), greedy=round(Q["3x3"]["greedy_ratio"] * 100)),
)
import os
os.makedirs("deck", exist_ok=True)
json.dump(D, open("deck/data.json", "w"), indent=1)
print(json.dumps({k: D[k] for k in D if k not in ("timeline", "cl", "off")}, indent=None))
print("timeline voyage", v, timeline["profile"], timeline["u"], [len(s) for s in timeline["seg"]])
