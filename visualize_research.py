"""Generate figures and statistics for one completed two-patent experiment."""
import argparse
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
METHODS = ["Baseline", "Structured", "Agentic"]
PATENTS = ["US12255560B2", "US12603467B2"]
METRICS = ["breadth", "novelty", "detectability", "fidelity", "abstraction_risk", "complexity"]
ALL_METRICS = METRICS + ["utility", "unsupported_count", "missing_count", "word_count"]


def save(folder, name, title, ylabel, ylim=None):
    plt.title(title)
    plt.ylabel(ylabel)
    if ylim is not None:
        plt.ylim(*ylim)
    plt.tight_layout()
    plt.savefig(folder / name, dpi=300)
    plt.close()


def visualize(folder, dataset=None):
    folder = Path(folder)
    if dataset is None:
        dataset = {"research_pilot": "pilot", "research_experiments": "research"}.get(folder.resolve().parent.name, "patents")
    documents = {"pilot": ["research1"], "research": ["research1", "research2"], "patents": PATENTS}[dataset]
    df = pd.read_csv(folder / "evaluation.csv")
    expected = {(p, m) for p in documents for m in METHODS}
    if len(df) != 3 * len(documents) or set(zip(df.patent_id, df.method)) != expected:
        raise ValueError(f"Expected all unique document/method pairs: {folder}")
    for col in ["model", "evaluator_model", "iterations"]:
        if df[col].nunique() != 1 or df[col].isna().any():
            raise ValueError(f"Mixed or missing {col}")
    if df.iterations.iloc[0] != 10 or df[ALL_METRICS].isna().any().any():
        raise ValueError("Expected ten iterations and complete scores")
    rows = []
    for patent in documents:
        result = json.loads((folder / f"{patent}.json").read_text())
        history = result["optimization_history"]
        if [h["iteration"] for h in history] != list(range(11)):
            raise ValueError(f"Incomplete history: {patent}")
        retained = None
        for h in history:
            if h["accepted"]:
                if retained is not None and h["utility"] <= retained:
                    raise ValueError(f"Non-improving accepted revision: {patent}")
                retained = h["utility"]
            if retained is None:
                raise ValueError("Missing initial accepted claim")
            rows.append(dict(patent_id=patent, iteration=h["iteration"],
                             candidate_utility=h["utility"], accepted_utility=retained,
                             accepted=h["accepted"]))
    trajectory = pd.DataFrame(rows)
    trajectory.to_csv(folder / "trajectory_raw.csv", index=False)
    curve = trajectory.groupby("iteration")[["candidate_utility", "accepted_utility"]].mean()
    curve.to_csv(folder / "trajectory_summary.csv")
    revisions = trajectory[trajectory.iteration > 0]
    acceptance = revisions.groupby("patent_id").accepted.agg(["sum", "count", "mean"])
    acceptance.columns = ["accepted_revisions", "attempted_revisions", "acceptance_rate"]
    acceptance.to_csv(folder / "acceptance_summary.csv")
    means = df.groupby("method")[ALL_METRICS].mean().reindex(METHODS).T
    means.to_csv(folder / "mean_scores.csv")
    df.groupby("method")[ALL_METRICS].agg(["mean", "std", "min", "max"]).reindex(METHODS).to_csv(folder / "summary_statistics.csv")
    means.subtract(means.Baseline, axis=0).divide(means.Baseline.replace(0, float("nan")), axis=0).mul(100).to_csv(folder / "percentage_change.csv")
    # Two observations: show individual points instead of implying precision with error bars.
    ax = means.loc["utility"].plot.bar(rot=0, figsize=(7, 5))
    for i, method in enumerate(METHODS):
        ax.scatter([i] * len(documents), df.loc[df.method == method, "utility"], color="black", zorder=3)
    save(folder, "utility.png", "Mean utility (dots: individual disclosures)", "Utility", (0, 1.05))
    means.loc[METRICS].plot.bar(figsize=(11, 5), rot=25)
    save(folder, "metrics.png", "Formulation metrics (risk and complexity: lower is better)", "Mean score", (0, 1))
    curve.rename(columns={"candidate_utility":"Candidate", "accepted_utility":"Retained"}).plot(marker="o", figsize=(8, 5))
    plt.xticks(range(11))
    plt.grid(alpha=.2)
    save(folder, "convergence.png", "Internal optimization trajectory", "Mean internal utility", (0, 1))
    ax = means.loc[["unsupported_count", "missing_count"]].rename(index={"unsupported_count":"Unsupported features", "missing_count":"Missing features"}).plot.bar(rot=0, figsize=(8, 5))
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.1f", padding=3)
    plt.ylim(0, max(1, means.loc[["unsupported_count", "missing_count"]].max().max()*1.2))
    save(folder, "feature_deficiencies.png", "Evaluator-identified deficiencies", "Mean count")
    paired = df.pivot(index="patent_id", columns="method", values="utility").reindex(columns=METHODS)
    paired.plot.bar(rot=0, figsize=(8, 5))
    save(folder, "patent_comparison.png", "Final utility by disclosure", "Utility", (0, 1))
    paired["Agentic_vs_Baseline"] = paired.Agentic - paired.Baseline
    paired["Agentic_vs_Structured"] = paired.Agentic - paired.Structured
    paired.to_csv(folder / "patent_comparison.csv")
    print(means.round(4).to_string())
    print(f"Accepted {revisions.accepted.sum()} / {len(revisions)} revisions")
    print(f"Saved figures and statistics in {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="e.g. model_experiments/gpt-6-luna")
    visualize(parser.parse_args().folder)
