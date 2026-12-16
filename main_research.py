import os
import argparse
import hashlib
import time
import csv
import json
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
PATENTS = ["US12255560B2", "US12603467B2"]
MODELS = ["gpt-6-luna", "gpt-5.4-mini", "gpt-6.1-terra", "gpt-6.2-sol"]
ITERATIONS = 10
load_dotenv(ROOT / ".env")
MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
EVALUATOR_MODEL = os.getenv("EVALUATOR_MODEL", "gpt-5.4")
RESULTS_DIR = ROOT / "model_experiments" / MODEL
client = None
CURRENT_PATENT = ""


def log_usage(response, model, stage, elapsed):
    u = response.usage
    details = getattr(u, "input_tokens_details", None)
    row = dict(patent_id=CURRENT_PATENT, model=model, stage=stage,
               input_tokens=u.input_tokens, cached_tokens=getattr(details, "cached_tokens", 0) or 0,
               output_tokens=u.output_tokens, seconds=round(elapsed, 3))
    path = RESULTS_DIR / "usage.csv"
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def ask_llm(prompt):
    start = time.monotonic()
    response = client.responses.create(model=MODEL, input=prompt, store=False)
    log_usage(response, MODEL, "generation", time.monotonic() - start)
    if not response.output_text.strip():
        raise ValueError("Empty claim response")
    return response.output_text


def ask_structured(prompt, schema, model=None):
    selected = model or MODEL
    start = time.monotonic()
    response = client.responses.parse(model=selected, input=prompt,
                                      text_format=schema, store=False)
    log_usage(response, selected, "final_evaluation" if model else schema.__name__,
              time.monotonic() - start)
    if response.output_parsed is None:
        raise ValueError("No structured response")
    return response.output_parsed.model_dump()

#read the files
def load_disclosure(filepath):
    return Path(filepath).read_text(
        encoding="utf-8"
    )

#method 1
DRAFT_INSTRUCTIONS = """
Draft one independent U.S. patent method claim
based on the invention disclosure.

Preserve the core inventive features.
Avoid unnecessary limitations.
Use consistent patent terminology.
Do not introduce unsupported technical features.

Return only the patent claim.
"""


def generate_baseline(disclosure):
    prompt = f"""
    {DRAFT_INSTRUCTIONS}

    INVENTION DISCLOSURE:
    {disclosure}
    """

    return ask_llm(prompt)

#baseline = generate_baseline(disclosure)
#print(baseline)

#method 2
class Relationship(BaseModel):
    source: str
    relation: str
    target: str


class KnowledgeGraph(BaseModel):
    entities: list[str]
    relationships: list[Relationship]
    inventive_features: list[str]
    optional_features: list[str]

def extract_dkg(disclosure):

    prompt = f"""
    Extract a structured representation of
    the invention described below.

    Identify:
    - Technical entities and components
    - Functional relationships between entities
    - Core features of the inventive contribution
    - Optional implementation details

    Only include information supported by
    the disclosure.

    Do not determine actual legal novelty.

    INVENTION DISCLOSURE:
    {disclosure}
    """

    return ask_structured(prompt, KnowledgeGraph)

#dkg = extract_dkg(disclosure)
#print(json.dumps(dkg, indent=2))

def generate_structured(disclosure, dkg):

    prompt = f"""
    {DRAFT_INSTRUCTIONS}

    Use the structured knowledge graph to
    identify essential technical relationships
    and avoid unnecessary optional limitations.

    INVENTION DISCLOSURE:
    {disclosure}

    KNOWLEDGE GRAPH:
    {json.dumps(dkg, indent=2)}
    """

    return ask_llm(prompt)

#structured = generate_structured(
#   disclosure, dkg
#)
#print(structured)


#Method 3
class ClaimScore(BaseModel):
    breadth: float = Field(ge=0, le=1)
    novelty: float = Field(ge=0, le=1)
    detectability: float = Field(ge=0, le=1)
    fidelity: float = Field(ge=0, le=1)
    abstraction_risk: float = Field(ge=0, le=1)
    complexity: float = Field(ge=0, le=1)

    unsupported_features: list[str]
    missing_features: list[str]
    feedback: list[str]

RUBRIC = """
Evaluate each metric on a scale of 0 to 1.

BREADTH:
Higher is better. Reward supported claim
breadth and penalize unnecessary limitations.

NOVELTY PRESERVATION:
Higher is better. Reward preservation of
the disclosed core inventive features.
Do not assess actual legal novelty.

DETECTABILITY:
Higher is better. Reward limitations that
can reasonably be observed or verified.

FORMULATION FIDELITY:
Higher is better. Evaluate antecedent basis,
terminology, logical order and claim structure.

ABSTRACTION RISK:
Higher is worse. Evaluate overly abstract,
unsupported or result-oriented language.

COMPLEXITY:
Higher is worse. Evaluate unnecessary length,
repetition and convoluted language.

Use 0 for the lowest level, 0.5 for a
moderate level and 1 for the highest level.

List unsupported features, missing core
features and actionable revision feedback.
"""

def score_claim(disclosure, dkg, claim):

    prompt = f"""
    Evaluate the following patent claim.

    {RUBRIC}

    INVENTION DISCLOSURE:
    {disclosure}

    KNOWLEDGE GRAPH:
    {json.dumps(dkg)}

    CLAIM:
    {claim}
    """

    return ask_structured(prompt, ClaimScore)

def utility(s):
    return (
        s["breadth"]
        + s["novelty"]
        + s["detectability"]
        + s["fidelity"]
        + (1 - s["abstraction_risk"])
        + (1 - s["complexity"])
    ) / 6


#scores = score_claim(
#    disclosure, dkg, structured
#)



def get_priorities(s):

    gaps = {
        "breadth": 1 - s["breadth"],
        "novelty": 1 - s["novelty"],
        "detectability": 1 - s["detectability"],
        "fidelity": 1 - s["fidelity"],
        "abstraction_risk": s["abstraction_risk"],
        "complexity": s["complexity"]
    }

    return sorted(
        gaps,
        key=gaps.get,
        reverse=True
    )[:2]

#revision agent
def revise_claim(disclosure, dkg, claim, scores):

    priorities = get_priorities(scores)

    prompt = f"""
    Improve the existing patent claim.

    PRIORITY METRICS:
    {priorities}

    SCORES AND FEEDBACK:
    {json.dumps(scores)}

    INVENTION DISCLOSURE:
    {disclosure}

    KNOWLEDGE GRAPH:
    {json.dumps(dkg)}

    CURRENT CLAIM:
    {claim}

    Address the identified weaknesses.
    Preserve the core inventive features.
    Do not introduce unsupported features.
    Preserve the independent method claim type.
    Avoid unnecessary changes.

    Return only the revised claim.
    """

    return ask_llm(prompt)



# Orchestrator
def optimize(disclosure, dkg, claim, iterations=3):

    scores = score_claim(disclosure, dkg, claim)

    history = [{
        "iteration": 0,
        "claim": claim,
        "scores": scores,
        "utility": utility(scores),
        "accepted": True,
        "accepted_utility": utility(scores)
    }]

    for i in range(1, iterations + 1):

        candidate = revise_claim(
            disclosure, dkg, claim, scores
        )

        new_scores = score_claim(
            disclosure, dkg, candidate
        )

        old_u = utility(scores)
        new_u = utility(new_scores)

        # Determine whether the candidate improves
        # utility without degrading core features.
        accepted = (
            new_u > old_u
            and new_scores["novelty"] >= scores["novelty"]
            and len(new_scores["unsupported_features"])
                <= len(scores["unsupported_features"])
            and len(new_scores["missing_features"])
                <= len(scores["missing_features"])
        )

        # Explain rejection reasons.
        if not accepted:

            if new_u <= old_u:
                print("  Rejected: Utility did not improve")

            if new_scores["novelty"] < scores["novelty"]:
                print("  Rejected: Novelty decreased")

            if len(new_scores["unsupported_features"]) > len(
                scores["unsupported_features"]
            ):
                print("  Rejected: More unsupported features")

            if len(new_scores["missing_features"]) > len(
                scores["missing_features"]
            ):
                print("  Rejected: More missing features")

        # Update current claim if accepted.
        if accepted:
            claim = candidate
            scores = new_scores

        # Record every iteration, accepted or rejected.
        history.append({
            "iteration": i,
            "claim": candidate,
            "scores": new_scores,
            "utility": new_u,
            "accepted": accepted,
            "accepted_utility": utility(scores)
        })

        print(
            f"Iteration {i}: "
            f"{old_u:.3f} -> {new_u:.3f} "
            f"Accepted: {accepted}"
        )

    return claim, history




#Combining the functions together

def process_patent(filepath):

    disclosure = load_disclosure(filepath)

    print("Generating baseline claim...")
    baseline = generate_baseline(disclosure)

    print("Extracting DKG...")
    dkg = extract_dkg(disclosure)

    print("Generating structured claim...")
    structured = generate_structured(
        disclosure, dkg
    )

    print("Optimizing claim...")
    optimized, history = optimize(
        disclosure,
        dkg,
        structured,
        iterations=ITERATIONS
    )

    # Verify all iterations were recorded
    expected = list(range(ITERATIONS + 1))
    actual = [h["iteration"] for h in history]

    if actual != expected:
        raise ValueError(
            f"Incomplete optimization history: {actual}"
        )

    result = {
        "patent_id": filepath.stem,
        "model": MODEL,
        "evaluator_model": EVALUATOR_MODEL,
        "disclosure_sha256": hashlib.sha256(disclosure.encode()).hexdigest(),
        "iterations": ITERATIONS,
        "knowledge_graph": dkg,
        "baseline_claim": baseline,
        "structured_claim": structured,
        "optimized_claim": optimized,
        "optimization_history": history
    }

    output = RESULTS_DIR / f"{filepath.stem}.json"

    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    tmp.replace(output)

    return result


#evaluate the claim with fresh call

def evaluate_final(disclosure, claim):

    prompt = f"""
    Independently evaluate the patent claim
    against the original invention disclosure.

    {RUBRIC}

    Identify the core inventive features directly
    from the disclosure.

    Evaluate critically and consistently.

    INVENTION DISCLOSURE:
    {disclosure}

    CLAIM:
    {claim}
    """

    return ask_structured(prompt, ClaimScore, model=EVALUATOR_MODEL)

#evaluate the three claim outputs
def evaluate_patent(filepath, result):

    disclosure = load_disclosure(filepath)

    methods = {
        "Baseline": result["baseline_claim"],
        "Structured": result["structured_claim"],
        "Agentic": result["optimized_claim"]
    }

    rows = []
    score_cache = {}

    for method, claim in methods.items():
        if claim not in score_cache:
            score_cache[claim] = evaluate_final(disclosure, claim)
        scores = score_cache[claim]

        rows.append({
            "patent_id": filepath.stem,
            "model": MODEL,
            "evaluator_model": EVALUATOR_MODEL,
            "iterations": ITERATIONS,
            "disclosure_sha256": result["disclosure_sha256"],
            "method": method,
            "breadth": scores["breadth"],
            "novelty": scores["novelty"],
            "detectability": scores["detectability"],
            "fidelity": scores["fidelity"],
            "abstraction_risk": scores["abstraction_risk"],
            "complexity": scores["complexity"],
            "utility": utility(scores),
            "unsupported_count": len(
                scores["unsupported_features"]
            ),
            "missing_count": len(
                scores["missing_features"]
            ),
            "word_count": len(claim.split()),
            "feedback": json.dumps(scores["feedback"]),
            "unsupported_features": json.dumps(scores["unsupported_features"]),
            "missing_features": json.dumps(scores["missing_features"])
        })

    return rows


def main():
    global MODEL, EVALUATOR_MODEL, RESULTS_DIR, client, CURRENT_PATENT
    parser = argparse.ArgumentParser(description="Single-paper pilot or original two-document experiments")
    parser.add_argument("--model", choices=MODELS, default=MODEL)
    parser.add_argument("--evaluator", default=EVALUATOR_MODEL)
    parser.add_argument("--dataset", choices=["patents", "research", "pilot"], default="pilot")
    args = parser.parse_args()
    MODEL, EVALUATOR_MODEL = args.model, args.evaluator
    base, documents = {
        "pilot": ("research_pilot", ["research1"]),
        "research": ("research_experiments", ["research1", "research2"]),
        "patents": ("model_experiments", PATENTS),
    }[args.dataset]
    RESULTS_DIR = ROOT / base / MODEL
    files = [ROOT / "disclosures" / (document + ".txt") for document in documents]
    for file in files:
        if not file.is_file() or not file.read_text(encoding="utf-8").strip():
            raise ValueError(f"Missing or empty disclosure: {file}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    client = OpenAI()
    print(f"Dataset: {args.dataset}; model: {MODEL}; evaluator: {EVALUATOR_MODEL}; iterations: {ITERATIONS}")
    all_rows = []
    for filepath in files:
        CURRENT_PATENT = filepath.stem
        print(f"\nProcessing {CURRENT_PATENT}")
        output = RESULTS_DIR / f"{CURRENT_PATENT}.json"
        if output.exists():
            result = json.loads(output.read_text(encoding="utf-8"))
            expected = (MODEL, EVALUATOR_MODEL, ITERATIONS,
                        hashlib.sha256(load_disclosure(filepath).encode()).hexdigest())
            actual = tuple(result.get(k) for k in ("model", "evaluator_model", "iterations", "disclosure_sha256"))
            if actual != expected or [h["iteration"] for h in result["optimization_history"]] != list(range(ITERATIONS + 1)):
                raise ValueError(f"Incompatible saved result: {output}. Archive the model folder before starting a new run.")
            print("Resuming saved claims from this experiment only.")
        else:
            result = process_patent(filepath)
        if "final_evaluations" not in result:
            print("Evaluating final claims...")
            result["final_evaluations"] = evaluate_patent(filepath, result)
            tmp = output.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
            tmp.replace(output)
        all_rows.extend(result["final_evaluations"])
        pd.DataFrame(all_rows).to_csv(RESULTS_DIR / "evaluation.csv", index=False)
    print(f"Experiment complete: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
