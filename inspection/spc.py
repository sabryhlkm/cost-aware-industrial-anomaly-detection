"""Simulate inspection rejection rates and statistical process control."""
import numpy as np


def simulated_spc(category, model, policy, cost, *, matched=False):
    """Use validation rates for nominal limits and test rates for simulated signal."""
    rows, summaries = [], []
    p0 = cost["p"]
    reference_fpr = policy["fpr"] if matched else policy["val_fpr"]
    reference_fnr = policy["fnr"] if matched else policy["val_fnr"]
    nominal = (1-p0)*reference_fpr + p0*(1-reference_fnr)
    n = 200
    ucl = min(1, nominal+3*np.sqrt(nominal*(1-nominal)/n))
    lcl = max(0, nominal-3*np.sqrt(nominal*(1-nominal)/n))
    for scenario in ("stable", "abrupt", "gradual"):
        for trial in range(100):
            rng = np.random.default_rng(trial+42)
            stable_alarms, post_alarms = 0, []
            for batch in range(60):
                p = p0
                if batch >= 20 and scenario == "abrupt":
                    p = .10
                elif batch >= 20 and scenario == "gradual":
                    p = p0 + (.10-p0)*(batch-19)/40
                defective = rng.binomial(n, p)
                rejected = rng.binomial(n-defective, policy["fpr"]) + rng.binomial(defective, 1-policy["fnr"])
                fraction = rejected / n
                alarm = fraction > ucl or fraction < lcl
                if batch < 20 or scenario == "stable":
                    stable_alarms += alarm
                elif alarm:
                    post_alarms.append(batch-20)
                if trial == 0:
                    rows.append(dict(category=category, model=model, scenario=scenario, batch=batch,
                                     prevalence=p, reject_fraction=fraction, center=nominal, ucl=ucl, lcl=lcl, alarm=alarm))
            summaries.append(dict(category=category, model=model, scenario=scenario, trial=trial,
                                  false_alarms=stable_alarms, stable_batches=60 if scenario=="stable" else 20,
                                  delay_batches=post_alarms[0] if post_alarms else np.nan))
    return rows, summaries
