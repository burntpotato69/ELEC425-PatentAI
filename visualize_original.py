
import pandas as pd
import matplotlib.pyplot as plt
import json
from pathlib import Path

RESULTS_DIR = Path("results")

df = pd.read_csv(
    RESULTS_DIR / "evaluation.csv"
)

methods = [
    "Baseline",
    "Structured",
    "Agentic"
]

metrics = [
    "breadth",
    "novelty",
    "detectability",
    "fidelity",
    "abstraction_risk",
    "complexity"
]

all_metrics = metrics + [
    "utility",
    "unsupported_count",
    "missing_count",
    "word_count"
]


# ==================================================
# VALIDATE EXPERIMENTAL DATA
# ==================================================

print("\nNumber of patents:")
print(df["patent_id"].nunique())

print("\nNumber of claims per method:")
print(df.groupby("method").size())

if df.duplicated(["patent_id", "method"]).any():
    raise ValueError("Duplicate evaluations found.")

if len(df) != 30 or df["patent_id"].nunique() != 10:
    raise ValueError("Expected 10 patents and 30 claims.")

if set(df["method"]) != set(methods):
    raise ValueError("Unexpected generation methods.")


# ==================================================
# FIGURE 1: OVERALL UTILITY
# ==================================================

summary = df.groupby("method")["utility"].agg(
    ["mean", "std"]
).reindex(methods)

ax = summary["mean"].plot(
    kind="bar",
    yerr=summary["std"].fillna(0),
    capsize=4,
    rot=0,
    figsize=(8, 5)
)

for i, value in enumerate(summary["mean"]):
    ax.text(
        i,
        value / 2,
        f"{value:.4f}",
        ha="center",
        color="white"
    )

plt.ylabel("Mean Utility")
plt.xlabel("Generation Method")
plt.title("Comparison of Claim Generation Methods")
plt.ylim(0, 1.05)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "utility.png",
    dpi=300
)

plt.close()


# ==================================================
# FIGURE 2: INDIVIDUAL FORMULATION METRICS
# ==================================================

metric_means = df.groupby("method")[
    metrics
].mean().reindex(methods)

metric_means.columns = [
    "Breadth",
    "Novelty",
    "Detectability",
    "Fidelity",
    "Abstraction Risk",
    "Complexity"
]

metric_means.T.plot(
    kind="bar",
    figsize=(11, 5)
)

plt.ylabel("Mean Score")
plt.xlabel("")
plt.title("Individual Formulation Metrics")
plt.ylim(0, 1)
plt.xticks(rotation=25, ha="right")
plt.legend(title="Generation Method")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "metrics.png",
    dpi=300
)

plt.close()


# ==================================================
# FIGURE 3: OPTIMIZATION TRAJECTORY
# ==================================================

rows = []

evaluated_patents = set(df["patent_id"])

for filepath in sorted(
    RESULTS_DIR.glob("US*.json")
):

    if filepath.stem not in evaluated_patents:
        continue

    result = json.loads(
        filepath.read_text()
    )

    history = result["optimization_history"]

    expected = list(
        range(result["iterations"] + 1)
    )

    actual = [
        h["iteration"] for h in history
    ]

    if actual != expected:
        raise ValueError(
            f"Incomplete history: {filepath.name}"
        )

    best_utility = None

    for entry in history:

        if entry["accepted"]:
            best_utility = entry["utility"]

        rows.append({
            "patent_id": filepath.stem,
            "iteration": entry["iteration"],
            "candidate_utility": entry["utility"],
            "accepted_utility": best_utility,
            "accepted": entry["accepted"]
        })

trajectory = pd.DataFrame(rows)

if set(trajectory["patent_id"]) != evaluated_patents:
    raise ValueError("Missing patent histories.")

trajectory.to_csv(
    RESULTS_DIR / "trajectory_raw.csv",
    index=False
)

print("\nSamples per iteration:")
print(trajectory.groupby("iteration").size())

mean_trajectory = trajectory.groupby(
    "iteration"
)[
    ["candidate_utility", "accepted_utility"]
].mean()

mean_trajectory.to_csv(
    RESULTS_DIR / "trajectory_summary.csv"
)

ax = mean_trajectory.plot(
    marker="o",
    figsize=(8, 5)
)

plt.xlabel("Optimization Iteration")
plt.ylabel("Mean Utility")
plt.title("Optimization Trajectory")
plt.xticks(mean_trajectory.index)
plt.ylim(0, 1)
plt.legend([
    "Candidate Utility",
    "Retained Utility"
])
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "convergence.png",
    dpi=300
)

plt.close()


# ==================================================
# FIGURE 4: UNSUPPORTED AND MISSING FEATURES
# ==================================================

feature_means = df.groupby("method")[
    ["unsupported_count", "missing_count"]
].mean().reindex(methods)

feature_means.columns = [
    "Unsupported Features",
    "Missing Features"
]

ax = feature_means.T.plot(
    kind="bar",
    figsize=(8, 5),
    rot=0
)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.2f",
        padding=3
    )

plt.ylabel("Mean Number of Features")
plt.xlabel("")
plt.title(
    "Technical Feature Deficiencies by Method"
)
plt.legend(title="Generation Method")

plt.ylim(
    0,
    max(1, feature_means.to_numpy().max() * 1.2)
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "feature_deficiencies.png",
    dpi=300
)

plt.close()


# ==================================================
# FIGURE 5: UTILITY BY INDIVIDUAL PATENT
# ==================================================

patent_comparison = df.pivot(
    index="patent_id",
    columns="method",
    values="utility"
).reindex(columns=methods)

patent_comparison.plot(
    kind="bar",
    figsize=(12, 5)
)

plt.ylabel("Utility")
plt.xlabel("Patent")
plt.title("Claim Utility Across Individual Patents")
plt.ylim(0, 1)
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "patent_comparison.png",
    dpi=300
)

plt.close()


# ==================================================
# SUMMARY STATISTICS
# ==================================================

summary_statistics = df.groupby("method")[
    all_metrics
].agg(
    ["mean", "std", "min", "max"]
).reindex(methods)

summary_statistics.to_csv(
    RESULTS_DIR / "summary_statistics.csv"
)


# ==================================================
# MEAN SCORES
# ==================================================

means = df.groupby("method")[
    all_metrics
].mean().reindex(methods).T

means.to_csv(
    RESULTS_DIR / "mean_scores.csv"
)

print("\nMean Scores:")
print(means.round(4).to_string())


# ==================================================
# PERCENTAGE CHANGE RELATIVE TO BASELINE
# ==================================================

baseline_means = means["Baseline"].replace(
    0, float("nan")
)

percentage_change = (
    means.subtract(means["Baseline"], axis=0)
    .divide(baseline_means, axis=0)
    * 100
)

percentage_change.to_csv(
    RESULTS_DIR / "percentage_change.csv"
)

print("\nPercentage Change from Baseline:")
print(percentage_change.round(2).to_string())


# ==================================================
# PER-PATENT COMPARISON
# ==================================================

patent_comparison["Agentic_vs_Baseline"] = (
    patent_comparison["Agentic"]
    - patent_comparison["Baseline"]
)

patent_comparison["Agentic_vs_Structured"] = (
    patent_comparison["Agentic"]
    - patent_comparison["Structured"]
)

patent_comparison.to_csv(
    RESULTS_DIR / "patent_comparison.csv"
)

print("\nUtility by Patent:")
print(patent_comparison.round(4).to_string())

wins = (
    patent_comparison["Agentic_vs_Baseline"] > 0
).sum()

print(
    f"\nAgentic outperformed baseline "
    f"on {wins} of {len(patent_comparison)} patents."
)


# ==================================================
# OPTIMIZATION ACCEPTANCE STATISTICS
# ==================================================

revisions = trajectory[
    trajectory["iteration"] > 0
]

acceptance_summary = revisions.groupby(
    "patent_id"
)["accepted"].agg(
    ["sum", "count", "mean"]
)

acceptance_summary.columns = [
    "accepted_revisions",
    "attempted_revisions",
    "acceptance_rate"
]

acceptance_summary.to_csv(
    RESULTS_DIR / "acceptance_summary.csv"
)

print("\nOptimization Acceptance Statistics:")
print(acceptance_summary.to_string())

print(
    "\nTotal accepted revisions:",
    revisions["accepted"].sum()
)

print(
    "Total attempted revisions:",
    len(revisions)
)

print(
    "Overall acceptance rate:",
    f"{revisions['accepted'].mean():.2%}"
)

print("\nAll figures and statistics saved.")
