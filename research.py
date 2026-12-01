"""Reproducible evaluation and explainability experiments for ResumeLens."""
import math
import numpy as np
import pandas as pd
import matcher
from eval_data import EVAL_SET, RESUMES


def ndcg(scores, labels, k=3):
    """Tie-aware normalized discounted cumulative gain for graded relevance."""
    def dcg(values):
        return sum((2 ** v - 1) / math.log2(i + 2) for i, v in enumerate(values[:k]))
    ideal = dcg(sorted(labels, reverse=True))
    if not ideal:
        return 0.0
    # Expected gain for a random ordering within each tied score group.
    ordered = sorted(zip(scores, labels), reverse=True)
    gains = []
    for score in sorted(set(scores), reverse=True):
        group = [2 ** label - 1 for s, label in ordered if s == score]
        gains.extend([sum(group) / len(group)] * len(group))
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k])) / ideal


def benchmark(model, strong, partial, weight):
    """Compare methods on the same fictional relevance labels; no training involved."""
    rows = []
    for job, (jd, labels) in EVAL_SET.items():
        reqs, skills = matcher.extract_requirements(jd), matcher.find_skills(jd)
        outcomes = [matcher.analyze_candidate(reqs, skills, RESUMES[n], model, strong, partial, weight)
                    for n in labels]
        methods = {"TF-IDF": [r['avg_keyword'] for r in outcomes],
                   "Skill mentions": [r['skill_score'] or 0 for r in outcomes]}
        if model is not None:
            methods["Transformer"] = [r['avg_semantic'] for r in outcomes]
        methods["Hybrid" if model is not None else "TF-IDF + skills"] = [r['score'] for r in outcomes]
        truth = list(labels.values())
        for method, scores in methods.items():
            top_labels = [v for s, v in zip(scores, truth) if s == max(scores)]
            corr = pd.Series(scores).rank().corr(pd.Series(truth).rank()) if len(set(scores)) > 1 else np.nan
            rows.append({"Job": job, "Method": method, "Top-1": sum(v == max(truth) for v in top_labels) / len(top_labels),
                         "NDCG@3": ndcg(scores, truth), "Spearman": corr})
    return pd.DataFrame(rows)


def sensitivity(results):
    """Ablate the skill weight without re-encoding any sentences."""
    rows = []
    for weight in np.linspace(0, 1, 11):
        for name, result in results.items():
            requirement, skill = result['requirement_score'], result['skill_score']
            score = requirement if skill is None else weight * requirement + (1 - weight) * skill
            rows.append({"Requirement weight": round(float(weight), 1), "Candidate": name, "Score": round(score, 2)})
    return pd.DataFrame(rows)


def stress_test(requirements, skills, text, model, strong, partial, weight):
    """Controlled perturbations: identity masking, duplicated lines, unrelated prose.

    Small score changes are desirable; this is not a fairness certification.
    """
    variants = {"Original": text, "Contact masking": matcher.anonymize(text),
                "Repeated resume": text + "\n" + text,
                "Unrelated sentence": text + "\nI enjoy gardening and hiking on weekends."}
    base = matcher.analyze_candidate(requirements, skills, text, model, strong, partial, weight)
    return pd.DataFrame([{"Variant": name, "Score": outcome['score'], "Change": round(outcome['score'] - base['score'], 1)}
                         for name, variant in variants.items()
                         if (outcome := matcher.analyze_candidate(requirements, skills, variant, model, strong, partial, weight))])


# Independent hand-authored retrieval examples, separate from the resume benchmark.
PARAPHRASES = [
    ("Build REST APIs for prediction services", "Created web endpoints that let other applications request model outputs."),
    ("Perform exploratory data analysis", "Investigated patterns and unusual observations in a dataset."),
    ("Deploy containerized applications", "Packaged software into isolated runtime environments and released it to servers."),
    ("Implement responsive web layouts", "Designed pages that adapt to different screen sizes."),
    ("Conduct sentiment analysis", "Identified positive and negative opinions in customer reviews."),
    ("Optimize database queries", "Reduced the execution time of requests to relational tables."),
    ("Communicate findings to stakeholders", "Explained research results to business decision makers."),
    ("Perform automated software testing", "Wrote scripts to verify that program behavior meets expectations."),
]


def inspect_evidence(requirement, resume, model):
    """Rank the same distinct resume sentences with each available retrieval method."""
    sentences = list(dict.fromkeys(matcher.split_units(resume)))
    if not requirement.strip() or not sentences:
        return pd.DataFrame()
    scores = {"TF-IDF": matcher.keyword_similarity([requirement], sentences)[0]}
    if model is not None:
        scores["MiniLM"] = matcher.semantic_similarity([requirement], sentences, model)[0]
    frame = pd.DataFrame({"Resume sentence": sentences})
    rank_columns = []
    for method, values in scores.items():
        frame[method] = values
        column = method + " rank"
        frame[column] = frame[method].rank(ascending=False, method="average")
        rank_columns.append(column)
    if len(rank_columns) > 1:
        # Reciprocal rank fusion gives each method an equal vote without
        # assuming its cosine scores are on the same scale.
        frame["Fusion score"] = (1 / (60 + frame[rank_columns])).sum(axis=1)
        return frame.sort_values("Fusion score", ascending=False, kind="stable")
    return frame.sort_values("TF-IDF", ascending=False, kind="stable")


def paraphrase_benchmark(model):
    """Each requirement has one relevant paraphrase among eight evidence choices."""
    queries, candidates = map(list, zip(*PARAPHRASES))
    methods = {'TF-IDF': matcher.keyword_similarity(queries, candidates)}
    if model is not None:
        methods['Transformer'] = matcher.semantic_similarity(queries, candidates, model)
    rows = []
    for method, matrix in methods.items():
        for i, query in enumerate(queries):
            scores = matrix[i]
            # Average rank within ties prevents an arbitrary candidate order inflating results.
            rank = 1 + int((scores > scores[i]).sum()) + (int((scores == scores[i]).sum()) - 1) / 2
            rows.append({'Method': method, 'Query': query, 'Expected evidence': candidates[i],
                         'Retrieved evidence': candidates[int(scores.argmax())], 'Rank': rank,
                         'Reciprocal rank': 1 / rank})
    return pd.DataFrame(rows)
