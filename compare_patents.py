"""Compare completed model runs on patents or research papers; no API calls."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from visualize_research import visualize, save, ROOT, PATENTS, METHODS, METRICS, ALL_METRICS

MODELS = ["gpt-6-luna", "gpt-5.4-mini", "gpt-6.1-terra"]


def compare(models, dataset="pilot"):
    folder_name, documents = {
        "pilot": ("research_pilot", ["research1"]),
        "research": ("research_experiments", ["research1", "research2"]),
        "patents": ("model_experiments", PATENTS),
    }[dataset]
    base = ROOT / folder_name
    out = base / ("comparison_" + "_".join(models))
    for model in models:
        folder = base / model
        required = [folder / "evaluation.csv"] + [folder / f"{doc}.json" for doc in documents]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing completed experiment files: " + ", ".join(missing))
    frames, curves, acceptance, usage = [], [], [], []
    for model in models:
        folder = base / model
        visualize(folder, dataset)  # validates inputs and regenerates per-model plots
        df = pd.read_csv(folder / "evaluation.csv")
        if set(df.model) != {model}:
            raise ValueError(f"Wrong model metadata: {folder}")
        frames.append(df)
        curves.append(pd.read_csv(folder / "trajectory_summary.csv").assign(model=model))
        acceptance.append(pd.read_csv(folder / "acceptance_summary.csv").assign(model=model))
        if (folder / "usage.csv").exists():
            usage.append(pd.read_csv(folder / "usage.csv").assign(pipeline_model=model))
    combined = pd.concat(frames, ignore_index=True)
    if combined.evaluator_model.nunique() != 1 or combined.iterations.nunique() != 1:
        raise ValueError("Evaluator and iteration count must match")
    if combined.groupby("patent_id").disclosure_sha256.nunique().ne(1).any():
        raise ValueError("Disclosure contents differ between models")
    out.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out / "combined_evaluation.csv", index=False)
    combined.groupby(["model", "method"])[ALL_METRICS].agg(["mean", "std"]).to_csv(out / "model_summary_statistics.csv")
    utility = combined.groupby(["model", "method"]).utility.mean().unstack().reindex(index=models, columns=METHODS)
    utility.to_csv(out / "model_utility.csv")
    ax = utility.plot.bar(rot=15, figsize=(10, 5))
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    save(out, "model_utility.png", f"Final utility by model and method (n={len(documents)})", "Utility", (0, 1.08))
    improvements = pd.DataFrame({"Structured − Baseline":utility.Structured-utility.Baseline,
                                 "Agentic − Structured":utility.Agentic-utility.Structured,
                                 "Agentic − Baseline":utility.Agentic-utility.Baseline})
    improvements.to_csv(out / "architecture_improvement.csv")
    improvements.plot.bar(rot=15, figsize=(10, 5))
    plt.axhline(0, color="black", linewidth=1)
    save(out, "architecture_improvement.png", "Architecture effect on final utility", "Absolute utility change")
    curve = pd.concat(curves, ignore_index=True)
    curve.to_csv(out / "model_trajectories.csv", index=False)
    for model in models:
        sub = curve[curve.model == model].sort_values("iteration")
        plt.plot(sub.iteration, sub.accepted_utility - sub.accepted_utility.iloc[0], marker="o", label=model)
    plt.legend()
    plt.xticks(range(11))
    save(out, "model_convergence.png", "Internal utility gain (model-specific scorers)", "Change from iteration 0")
    rates = pd.concat(acceptance).groupby("model")[["accepted_revisions", "attempted_revisions"]].sum().reindex(models)
    rates["acceptance_rate"] = rates.accepted_revisions / rates.attempted_revisions
    rates.to_csv(out / "model_acceptance.csv")
    ax = rates.acceptance_rate.mul(100).plot.bar(rot=15, figsize=(8, 5))
    ax.bar_label(ax.containers[0], fmt="%.1f%%")
    save(out, "model_acceptance.png", "Revision acceptance by model-specific scorer", "Acceptance (%)", (0, 105))
    agentic = combined[combined.method == "Agentic"]
    agentic.groupby("model")[METRICS].mean().reindex(models).T.plot.bar(rot=25, figsize=(12, 5))
    save(out, "model_metrics.png", "Agentic final formulation metrics", "Mean score", (0, 1))
    agentic.groupby("model")[["unsupported_count", "missing_count"]].mean().reindex(models).T.plot.bar(rot=0, figsize=(10, 5))
    save(out, "model_deficiencies.png", "Agentic final evaluator-identified deficiencies", "Mean count")
    for patent in documents:
        sub = combined[combined.patent_id == patent].pivot(index="model", columns="method", values="utility").reindex(index=models, columns=METHODS)
        sub.to_csv(out / f"{patent}_comparison.csv")
        sub.plot.bar(rot=15, figsize=(10, 5))
        save(out, f"{patent}_comparison.png", f"Final utility: {patent}", "Utility", (0, 1))
    if usage:
        tokens = pd.concat(usage, ignore_index=True)
        tokens.to_csv(out / "combined_usage.csv", index=False)
        tokens.groupby(["pipeline_model", "model"])[["input_tokens", "cached_tokens", "output_tokens", "seconds"]].sum().to_csv(out / "usage_summary.csv")
    print("\nMean final utility:\n", utility.round(4).to_string())
    print("\nArchitecture effects:\n", improvements.round(4).to_string())
    print(f"\nComparison saved: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--dataset", choices=["patents", "research", "pilot"], default="pilot")
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models):
        parser.error("Duplicate model names")
    compare(args.models, args.dataset)
