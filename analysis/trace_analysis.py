"""Statistical analysis of the TRACE expert ratings (Table 4 and Multimedia Appendix 1, section S1.9).

Usage: python analysis/trace_analysis.py ratings/TRACE_ratings.csv
Requires: pandas, numpy, scipy, scikit-posthocs, statsmodels, krippendorff
"""
import sys
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare
from statsmodels.stats.multitest import multipletests
import scikit_posthocs as sp
import krippendorff

SYSTEMS = ["gpt4omini", "geminipro", "mistral", "human"]
DOMAINS = ["Trustworthiness", "Relevance", "Accuracy", "Comprehensiveness", "Expression"]

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "ratings/TRACE_ratings.csv")
n_raw = len(df)
df = df.drop_duplicates(["evaluator", "session"], keep="first").reset_index(drop=True)
for s in SYSTEMS:
    df[f"{s}_Overall"] = df[[f"{s}_{d}" for d in DOMAINS]].mean(axis=1)
print(f"submissions {n_raw}; rating instances after removing duplicates {len(df)}; "
      f"evaluators {df.evaluator.nunique()}; sessions {df.session.nunique()}")
print("evaluators per session:", df.groupby("session").size().value_counts().sort_index().to_dict())

print("\nTable 4. Mean (SD)")
t4 = pd.DataFrame({d: {s: f"{df[f'{s}_{d}'].mean():.2f} ({df[f'{s}_{d}'].std(ddof=1):.2f})" for s in SYSTEMS}
                   for d in DOMAINS + ["Overall"]})
print(t4.to_string())

def friedman(frame, d):
    M = frame[[f"{s}_{d}" for s in SYSTEMS]].to_numpy(float)
    stat, p = friedmanchisquare(*M.T)
    return stat, p, sp.posthoc_nemenyi_friedman(M)

print("\nPanel A. Friedman tests (blocks = rating instances; Holm across the five domains)")
res = {d: friedman(df, d) for d in DOMAINS + ["Overall"]}
holm = multipletests([res[d][1] for d in DOMAINS], method="holm")[1]
avg = df.groupby("session")[[f"{s}_{d}" for s in SYSTEMS for d in DOMAINS + ["Overall"]]].mean()
res_avg = {d: friedman(avg, d) for d in DOMAINS + ["Overall"]}
holm_avg = multipletests([res_avg[d][1] for d in DOMAINS], method="holm")[1]
for i, d in enumerate(DOMAINS + ["Overall"]):
    h = holm[i] if i < 5 else np.nan; ha = holm_avg[i] if i < 5 else np.nan
    print(f"{d:18s} chi2={res[d][0]:6.2f} P={res[d][1]:.4f} Holm={h:.4f} | averaged within session (n={len(avg)}): "
          f"chi2={res_avg[d][0]:6.2f} P={res_avg[d][1]:.4f} Holm={ha:.4f}")

print("\nPanel B. Nemenyi post hoc P values")
pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
out = pd.DataFrame({d: [res[d][2].iloc[i, j] for i, j in pairs] for d in DOMAINS + ["Overall"]},
                   index=[f"{SYSTEMS[i]} vs {SYSTEMS[j]}" for i, j in pairs])
print(out.round(3).to_string())

print("\nPanel C. Ordinal Krippendorff alpha (notes rated by at least two evaluators; bootstrap over sessions)")
multi = df.groupby("session").filter(lambda g: len(g) >= 2)
sessions = multi.session.unique(); evals = sorted(df.evaluator.unique())
rng = np.random.default_rng(0)
blocks = {}
for d in DOMAINS + ["Overall"]:
    for s_id in sessions:
        g = multi[multi.session == s_id].set_index("evaluator")
        blocks[(d, s_id)] = np.array([g[f"{s}_{d}"].reindex(evals).to_numpy(float) for s in SYSTEMS]).T
def alpha(sess, d):
    M = np.concatenate([blocks[(d, s_id)] for s_id in sess], axis=1)
    level = "ordinal"
    return krippendorff.alpha(reliability_data=M, level_of_measurement=level)
for d in DOMAINS + ["Overall"]:
    a = alpha(sessions, d)
    bs = [alpha(rng.choice(sessions, len(sessions), replace=True), d) for _ in range(1000)]
    print(f"{d:18s} alpha={a:.3f} (95% CI {np.percentile(bs, 2.5):.3f} to {np.percentile(bs, 97.5):.3f}); units={4 * len(sessions)}")
