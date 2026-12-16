import os
import json
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()

#AI setup: gpt 5.4 mini
client = OpenAI()
MODEL = os.getenv("OPENAI_MODEL")

ITERATIONS = 10

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

print(f"Using model: {MODEL}")
print(f"Optimization iterations: {ITERATIONS}")


def ask_llm(prompt):
    response = client.responses.create(
        model=MODEL,
        input=prompt,
        store=False
    )

    return response.output_text


def ask_structured(prompt, schema):
    response = client.responses.parse(
        model=MODEL,
        input=prompt,
        text_format=schema,
        store=False
    )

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
        "iterations": ITERATIONS,
        "knowledge_graph": dkg,
        "baseline_claim": baseline,
        "structured_claim": structured,
        "optimized_claim": optimized,
        "optimization_history": history
    }

    output = RESULTS_DIR / f"{filepath.stem}.json"

    output.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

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

    return ask_structured(prompt, ClaimScore)

#evaluate the three claim outputs
def evaluate_patent(filepath, result):

    disclosure = load_disclosure(filepath)

    methods = {
        "Baseline": result["baseline_claim"],
        "Structured": result["structured_claim"],
        "Agentic": result["optimized_claim"]
    }

    rows = []

    for method, claim in methods.items():

        scores = evaluate_final(
            disclosure, claim
        )

        rows.append({
            "patent_id": filepath.stem,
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
            "feedback": json.dumps(scores["feedback"])
        })

    return rows


#run on all ten patents

if __name__ == "__main__":

    all_rows = []

    files = sorted(
        Path("disclosures").glob("*.txt")
    )

    for filepath in files:

        print(f"\nProcessing {filepath.stem}")

        output = RESULTS_DIR / f"{filepath.stem}.json"

        if output.exists():

            result = json.loads(
                output.read_text(encoding="utf-8")
            )

            if result["model"] != MODEL:
                raise ValueError(
                    "Existing results use another model."
                )

            if result.get("iterations") != ITERATIONS:
                raise ValueError(
                    "Incorrect iteration count."
                )

            expected = list(range(ITERATIONS + 1))
            actual = [
                h["iteration"]
                for h in result["optimization_history"]
            ]

            if actual != expected:
                raise ValueError(
                    "Incomplete optimization history."
                )

            print("Resuming completed patent.")

        else:

            result = process_patent(filepath)

        print("Evaluating final claims...")

        rows = evaluate_patent(filepath, result)

        all_rows.extend(rows)

        pd.DataFrame(all_rows).to_csv(
            RESULTS_DIR / "evaluation.csv",
            index=False
        )

    print("\nExperiment complete.")
