"""Refresh reference policies and quantify exact error bounds without refitting."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from inspection.spc import simulated_spc
from inspection.economics import choose, evaluate, expected_cost, sweep
from inspection.uncertainty import clopper_pearson

RESULTS = Path("results")
REVIEW = RESULTS/"review"
REPORT = Path("docs/report_materials")


def refresh_references(cost):
    policies = pd.read_csv(RESULTS/"policies.csv",float_precision="round_trip")
    checks, sweeps = [], []
    for (category, model), model_rows in policies.groupby(["category","model"], sort=False):
        path = RESULTS/category
        val = pd.read_csv(path/f"{model}_validation.csv")
        curve = sweep(val.label, val.score, cost)
        sweeps.append(curve.assign(category=category, model=model))
        for policy in ("economic","f1","youden"):
            indices = model_rows[model_rows.policy==policy].index
            np.testing.assert_allclose(policies.loc[indices,"threshold"], choose(curve,policy).threshold)
        for split in ("validation","test"):
            frame = pd.read_csv(path/f"{model}_{split}.csv")
            for label, old_threshold, threshold in [("reject_all",val.score.min(),-np.inf),
                                                   ("accept_all",np.inf,np.inf)]:
                old = evaluate(frame.label, frame.score>=old_threshold, cost)
                new = evaluate(frame.label, frame.score>=threshold, cost)
                ix = model_rows[(model_rows.policy==label) & (model_rows.split==split)].index
                for key, value in new.items():
                    policies.loc[ix,key] = value
                policies.loc[ix,"threshold"] = threshold
                checks.append(dict(category=category,model=model,split=split,policy=label,
                                   old_threshold=old_threshold,new_threshold=threshold,
                                   **{f"{when}_{key}":values[key] for when,values in [("old",old),("new",new)]
                                      for key in ("tn","fp","tp","fn","fpr","fnr","observed_cost","expected_cost","production_cost")}))
    policies.to_csv(RESULTS/"policies.csv",index=False)
    pd.concat(sweeps,ignore_index=True).to_csv(RESULTS/"thresholds.csv",index=False)
    pd.DataFrame(checks).to_csv(REVIEW/"reference_policy_corrections.csv",index=False)
    return policies


def exact_intervals(policies, cost):
    intervals, envelope, summary = [], [], []
    for row in policies.query("split == 'test' and policy in ['economic','f1']").itertuples():
        key = dict(category=row.category,model=row.model,policy=row.policy)
        report = dict(**key)
        limits = {}
        for error, events, count in [("FPR",row.fp,row.fp+row.tn),("FNR",row.fn,row.fn+row.tp)]:
            low, high = clopper_pearson(events,count)
            limits[error] = (low,high)
            observed = events/count
            intervals.append(dict(**key,rate=error,events=events,count=count,observed=observed,
                                  lower=low,upper=high,confidence=.95))
            report[error] = f"{events}/{count} ({observed:.1%}), [{low:.2%}, {high:.2%}]"
        corners = [expected_cost(fp,fn,cost) for fp in limits["FPR"] for fn in limits["FNR"]]
        envelope.append(dict(**key,point_usd_per_product=row.expected_cost,
                             illustrative_lower_usd_per_product=min(corners),
                             illustrative_upper_usd_per_product=max(corners),
                             illustrative_lower_production_usd=min(corners)*cost["volume"],
                             illustrative_upper_production_usd=max(corners)*cost["volume"],
                             production_prevalence=cost["p"],volume=cost["volume"],
                             marginal_confidence=.95, joint_coverage_claim=False))
        summary.append(report)
    frame = pd.DataFrame(intervals)
    frame.to_csv(REVIEW/"exact_binomial_intervals.csv",index=False)
    pd.DataFrame(envelope).to_csv(REVIEW/"illustrative_economic_uncertainty.csv",index=False)
    lines = ["# Exact held-out error intervals","",
             "Two-sided 95% Clopper–Pearson intervals conditional on the validation-selected thresholds.","",
             "| Category | Model | Policy | FPR and 95% interval | FNR and 95% interval |",
             "|---|---|---|---|---|"]
    for row in summary:
        lines.append("| "+" | ".join(str(v) for v in row.values())+" |")
    (REPORT/"exact_error_intervals.md").write_text("\n".join(lines)+"\n")
    fig, axes = plt.subplots(2,2,figsize=(12,8),sharex=True,sharey=True,layout="constrained")
    for j, policy in enumerate(("economic","f1")):
        for i, rate in enumerate(("FPR","FNR")):
            ax = axes[i,j]
            entries = frame.query("policy == @policy and rate == @rate").sort_values(["category","model"])
            for position,r in enumerate(entries.itertuples()):
                ax.errorbar(r.observed*100, position,
                            xerr=[[(r.observed-r.lower)*100],[(r.upper-r.observed)*100]],
                            fmt="o", capsize=4, color="#136f89" if r.model=="patchcore" else "#ae5719")
            ax.set(yticks=range(len(entries)),
                   yticklabels=[f"{r.category.replace('_',' ').title()} · {r.model}" for r in entries.itertuples()],
                   title=f"{policy.upper() if policy=='f1' else 'Cost-optimized'} policy · {rate}",
                   xlabel="Observed rate and exact 95% interval (%)", xlim=(-2,102))
            ax.grid(axis="x",alpha=.25)
    fig.savefig(RESULTS/"figures"/"exact_error_intervals.png",dpi=180)
    plt.close(fig)


def compare_spc(policies, cost):
    source = pd.read_csv(RESULTS/"spc_trials.csv").assign(calibration="validation/test mismatch")
    matched, examples = [], []
    for (category,model), frame in policies.query("policy == 'economic'").groupby(["category","model"]):
        rows = frame.set_index("split")
        test, val = rows.loc["test"], rows.loc["validation"]
        policy = dict(fpr=test.fpr,fnr=test.fnr,val_fpr=val.fpr,val_fnr=val.fnr)
        paths, trials = simulated_spc(category,model,policy,cost,matched=True)
        matched.extend(trials)
        examples.extend(paths)
    trials = pd.DataFrame(matched)
    trials.to_csv(REVIEW/"spc_matched_trials.csv",index=False)
    pd.DataFrame(examples).to_csv(REVIEW/"spc_matched_batch_example.csv",index=False)
    both = pd.concat([source,trials.assign(calibration="idealized matched")],ignore_index=True)
    both["detected"] = both.delay_batches.notna()
    summary = both.groupby(["category","model","calibration","scenario"]).agg(
        stable_alarms=("false_alarms","sum"),stable_batches=("stable_batches","sum"),
        alarm_detection_fraction=("detected","mean"), median_delay_if_detected=("delay_batches","median"))
    summary["stable_false_alarm_rate"] = summary.stable_alarms/summary.stable_batches
    summary.reset_index().to_csv(REVIEW/"spc_calibration_comparison.csv",index=False)
    base = summary.reset_index().query("scenario in ['stable','abrupt']").copy()
    base["case"] = base.category.str.replace("_"," ").str.title()+" · "+base.model
    fig, axes = plt.subplots(1,3,figsize=(15,5),layout="constrained")
    for ax, scenario, field, title in zip(axes,["stable","abrupt","abrupt"],
        ["stable_false_alarm_rate","alarm_detection_fraction","median_delay_if_detected"],
        ["Stable batch alarm rate","Abrupt shift detected","Median delay if detected (batches)"],strict=True):
        pivot = base[base.scenario==scenario].pivot(index="case",columns="calibration",values=field)
        if field!="median_delay_if_detected":
            pivot *= 100
            title += " (%)"
        pivot.plot.barh(ax=ax,color=["#136f89","#ae5719"],legend=(ax is axes[0]))
        ax.set(xlabel=title,ylabel="")
    fig.savefig(RESULTS/"figures"/"spc_calibration_comparison.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    REVIEW.mkdir(exist_ok=True)
    cost = yaml.safe_load(Path("inspection/ui/config.yml").read_text())["cost"]
    policies = refresh_references(cost)
    exact_intervals(policies,cost)
    compare_spc(policies,cost)
