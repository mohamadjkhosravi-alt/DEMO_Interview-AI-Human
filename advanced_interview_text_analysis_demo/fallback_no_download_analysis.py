"""
No-download fallback demo.

This script runs without HuggingFace/OpenAI/NRC/LIWC software.
It uses transparent dictionaries to create VADER-like, NRC-like, and LIWC-style variables,
then runs prediction with scikit-learn.
"""

import re
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error

df = pd.read_csv("demo_interviews_participant_level.csv")

def tokenize(text):
    return re.findall(r"[a-zA-Z']+", str(text).lower())

def score(text, words):
    toks = tokenize(text)
    if not toks:
        return 0
    return 100 * sum(t in words for t in toks) / len(toks)

dicts = {
    "simple_positive": {"good", "important", "help", "helping", "valuable", "fair", "kind", "generous", "compassion", "empathy", "trust", "clear"},
    "simple_negative": {"worried", "skeptical", "selfish", "fake", "waste", "judged", "shame", "embarrassed", "cold", "cynical"},
    "self_promotion": {"moral", "ethical", "caring", "kind", "generous", "responsible", "compassion", "empathy", "values"},
    "constraints": {"money", "rent", "bills", "budget", "lunch", "gas", "expenses", "cost", "keep"},
    "trust": {"trust", "transparent", "clear", "evidence", "proof", "reputable", "local", "legitimate"},
    "social_pressure": {"judged", "embarrassed", "shame", "approval", "image", "impression", "reputation", "seen"},
    "moral_language": {"moral", "ethical", "right", "duty", "responsibility", "values", "ideal", "selfish"}
}

for name, words in dicts.items():
    df[name] = df["full_transcript_text"].apply(lambda x: score(x, words))

df["simple_net_sentiment"] = df["simple_positive"] - df["simple_negative"]

features = list(dicts.keys()) + ["simple_net_sentiment"]
X = df[features].values
y_condition = df["human_interviewer"].values
y_donation = df["donation_amount"].values

clf = LogisticRegression(max_iter=1000)
pred_condition = cross_val_predict(clf, X, y_condition, cv=LeaveOneOut())

reg = Ridge(alpha=1.0)
pred_donation = cross_val_predict(reg, X, y_donation, cv=LeaveOneOut())

df["predicted_condition"] = np.where(pred_condition == 1, "Human", "AI")
df["predicted_donation"] = np.round(pred_donation, 2)

comparison = df.groupby("condition")[features + ["donation_amount"]].mean().T
comparison["Human_minus_AI"] = comparison["Human"] - comparison["AI"]

df.to_csv("fallback_features_and_predictions.csv", index=False)
comparison.to_csv("fallback_group_comparisons.csv")

print("Condition prediction accuracy:", round(accuracy_score(y_condition, pred_condition), 3))
print("Donation prediction MAE:", round(mean_absolute_error(y_donation, pred_donation), 3))
print("\nGroup comparisons:")
print(comparison.round(3))
