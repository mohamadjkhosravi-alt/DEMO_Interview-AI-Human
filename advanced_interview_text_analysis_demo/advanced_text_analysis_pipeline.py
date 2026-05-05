"""
Advanced demo text-analysis pipeline for AI vs Human interview transcripts.

This file shows how to run several possible approaches:

1. VADER sentiment
2. NRC Emotion Lexicon
3. LIWC-style categories
4. HuggingFace transformer sentiment
5. OpenAI/GPT-based coding with a predefined rubric
6. Sentence embeddings + supervised prediction


"""

import os
import re
import json
import numpy as np
import pandas as pd

# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv("demo_interviews_participant_level.csv")
turn_df = pd.read_csv("demo_interviews_turn_level.csv")

# -----------------------------
# Helper functions
# -----------------------------
def tokenize(text):
    return re.findall(r"[a-zA-Z']+", str(text).lower())

def normalized_count(text, lexicon):
    toks = tokenize(text)
    if len(toks) == 0:
        return 0.0
    unigram_terms = {t for t in lexicon if " " not in t}
    phrase_terms = {t for t in lexicon if " " in t}
    count = sum(1 for t in toks if t in unigram_terms)
    low = str(text).lower()
    count += sum(low.count(term) for term in phrase_terms)
    return 100 * count / len(toks)

# -----------------------------
# 1) VADER sentiment
# -----------------------------
def add_vader_scores(df):
    """
    
    """
    try:
        import nltk
        from nltk.sentiment import SentimentIntensityAnalyzer
        try:
            _ = nltk.data.find("sentiment/vader_lexicon.zip")
        except LookupError:
            nltk.download("vader_lexicon")
        sia = SentimentIntensityAnalyzer()
        scores = df["full_transcript_text"].apply(lambda x: sia.polarity_scores(str(x)))
        vader_df = pd.json_normalize(scores)
        vader_df = vader_df.add_prefix("vader_")
        return pd.concat([df.reset_index(drop=True), vader_df.reset_index(drop=True)], axis=1)
    except Exception as e:
        print("VADER could not run:", e)
        df["vader_neg"] = np.nan
        df["vader_neu"] = np.nan
        df["vader_pos"] = np.nan
        df["vader_compound"] = np.nan
        return df

df = add_vader_scores(df)

# -----------------------------
# 2) NRC Emotion Lexicon style demo
# -----------------------------

nrc_demo = {
    "joy": {"love", "solidarity", "hope", "kindness", "compassion", "generous", "help", "helping", "valuable"},
    "trust": {"trust", "transparent", "evidence", "proof", "reputable", "local", "clear", "legitimate"},
    "fear": {"worried", "worry", "anxious", "nervous", "shame", "embarrassed", "judged"},
    "anger": {"selfish", "cold", "fake", "waste", "cynical"},
    "sadness": {"poor", "suffering", "vulnerable", "bad", "struggling"},
    "anticipation": {"intend", "intention", "plan", "future", "expect", "follow"},
    "disgust": {"marketing", "performative", "showmanship", "excuses"},
    "surprise": {"suddenly", "actually", "honestly"}
}

for emotion, words in nrc_demo.items():
    df[f"nrc_{emotion}"] = df["full_transcript_text"].apply(lambda x: normalized_count(x, words))

# -----------------------------
# 3) LIWC-style categories
# -----------------------------
# 
liwc_style = {
    "liwc_style_self_focus": {"i", "me", "my", "myself"},
    "liwc_style_social": {"people", "person", "community", "society", "others", "someone", "families"},
    "liwc_style_moral": {"moral", "ethical", "right", "duty", "responsibility", "responsible", "values", "ideal"},
    "liwc_style_money": {"money", "dollars", "bills", "rent", "lunch", "gas", "expenses", "budget", "cost"},
    "liwc_style_certainty": {"always", "definitely", "clearly", "must", "should", "will"},
    "liwc_style_tentative": {"maybe", "probably", "sometimes", "might", "could", "perhaps"},
    "liwc_style_anxiety": {"worried", "anxious", "nervous", "embarrassed", "judged", "shame"},
    "liwc_style_prosocial": {"help", "helping", "donate", "give", "charity", "support", "generous", "compassion"}
}

for cat, words in liwc_style.items():
    df[cat] = df["full_transcript_text"].apply(lambda x: normalized_count(x, words))

# -----------------------------
# 4) HuggingFace transformer sentiment
# -----------------------------
def add_huggingface_sentiment(df):
    """
   
    """
    try:
        from transformers import pipeline
        sentiment_pipe = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
        labels = []
        scores = []
        for text in df["full_transcript_text"]:
            # Truncate because many transformer classifiers have token limits.
            result = sentiment_pipe(str(text)[:2000])[0]
            labels.append(result["label"])
            scores.append(result["score"])
        df["hf_sentiment_label"] = labels
        df["hf_sentiment_score"] = scores
    except Exception as e:
        print("HuggingFace sentiment could not run:", e)
        df["hf_sentiment_label"] = ""
        df["hf_sentiment_score"] = np.nan
    return df

df = add_huggingface_sentiment(df)

# -----------------------------
# 5) OpenAI/GPT-based coding with predefined rubric
# -----------------------------
RUBRIC = """
Code the interview transcript on 0-4 scales.

Return valid JSON only with these keys:
- self_promotion: 0 means none, 4 means strong desire to look moral/generous/caring.
- honesty_about_constraints: 0 means avoids constraints, 4 means openly discusses budget, self-interest, or limits.
- moralization: 0 means no moral language, 4 means strong moral/ethical framing.
- trust_concern: 0 means no trust concern, 4 means strong concern about charity trust/transparency.
- social_desirability_pressure: 0 means no pressure, 4 means strong concern about judgment or impression management.

Transcript:
"""

def add_gpt_rubric_scores(df):
    """
    Requires:
        pip install openai
        Environment variable: OPENAI_API_KEY
    """
    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY not set. Skipping GPT rubric coding.")
        for col in ["gpt_self_promotion", "gpt_honesty_about_constraints", "gpt_moralization", "gpt_trust_concern", "gpt_social_desirability_pressure"]:
            df[col] = np.nan
        return df

    try:
        from openai import OpenAI
        client = OpenAI()
        rows = []
        for text in df["full_transcript_text"]:
            response = client.responses.create(
                model="gpt-4.1-mini",
                input=RUBRIC + str(text)
            )
            raw = response.output_text.strip()
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = {
                    "self_promotion": np.nan,
                    "honesty_about_constraints": np.nan,
                    "moralization": np.nan,
                    "trust_concern": np.nan,
                    "social_desirability_pressure": np.nan
                }
            rows.append(parsed)
        coded = pd.DataFrame(rows).add_prefix("gpt_")
        return pd.concat([df.reset_index(drop=True), coded.reset_index(drop=True)], axis=1)
    except Exception as e:
        print("GPT rubric coding could not run:", e)
        for col in ["gpt_self_promotion", "gpt_honesty_about_constraints", "gpt_moralization", "gpt_trust_concern", "gpt_social_desirability_pressure"]:
            df[col] = np.nan
        return df

df = add_gpt_rubric_scores(df)

# -----------------------------
# 6) Sentence embeddings + supervised prediction
# -----------------------------
# A) Use all available numeric text features for simple prediction.
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error

numeric_features = [
    c for c in df.columns
    if c.startswith("vader_")
    or c.startswith("nrc_")
    or c.startswith("liwc_style_")
    or c.startswith("gpt_")
]

# Keep columns with at least some non-missing variation.
usable_features = []
for c in numeric_features:
    if df[c].notna().sum() >= 3 and df[c].nunique(dropna=True) > 1:
        usable_features.append(c)

X = df[usable_features].fillna(df[usable_features].mean()).values
y_condition = df["human_interviewer"].values
y_donation = df["donation_amount"].values

if len(usable_features) > 0:
    clf = LogisticRegression(max_iter=1000)
    pred_condition = cross_val_predict(clf, X, y_condition, cv=LeaveOneOut())
    condition_accuracy = accuracy_score(y_condition, pred_condition)

    reg = Ridge(alpha=1.0)
    pred_donation = cross_val_predict(reg, X, y_donation, cv=LeaveOneOut())
    donation_mae = mean_absolute_error(y_donation, pred_donation)
else:
    pred_condition = np.repeat(0, len(df))
    condition_accuracy = np.nan
    pred_donation = np.repeat(np.nan, len(df))
    donation_mae = np.nan

df["predicted_human_from_text_features"] = pred_condition
df["predicted_condition_from_text_features"] = np.where(pred_condition == 1, "Human", "AI")
df["predicted_donation_from_text_features"] = np.round(pred_donation, 2)

# B) Optional: sentence embeddings
def add_embedding_predictions(df):
    """
    Uses sentence-transformers embeddings + logistic/ridge prediction.
    
    """
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        E = model.encode(df["full_transcript_text"].astype(str).tolist(), show_progress_bar=False)

        clf = LogisticRegression(max_iter=1000)
        pred_condition_emb = cross_val_predict(clf, E, y_condition, cv=LeaveOneOut())
        acc_emb = accuracy_score(y_condition, pred_condition_emb)

        reg = Ridge(alpha=1.0)
        pred_donation_emb = cross_val_predict(reg, E, y_donation, cv=LeaveOneOut())
        mae_emb = mean_absolute_error(y_donation, pred_donation_emb)

        df["predicted_condition_from_embeddings"] = np.where(pred_condition_emb == 1, "Human", "AI")
        df["predicted_donation_from_embeddings"] = np.round(pred_donation_emb, 2)
        return df, acc_emb, mae_emb
    except Exception as e:
        print("Sentence embeddings could not run:", e)
        df["predicted_condition_from_embeddings"] = ""
        df["predicted_donation_from_embeddings"] = np.nan
        return df, np.nan, np.nan

df, embedding_condition_accuracy, embedding_donation_mae = add_embedding_predictions(df)

# -----------------------------
# Group comparisons
# -----------------------------
comparison_cols = usable_features + ["donation_amount"]
group_means = df.groupby("condition")[comparison_cols].mean(numeric_only=True).T
group_means["Human_minus_AI"] = group_means.get("Human", np.nan) - group_means.get("AI", np.nan)
group_means = group_means.reset_index().rename(columns={"index": "measure"})

# -----------------------------
# Save outputs
# -----------------------------
df.to_csv("advanced_participant_features_and_predictions.csv", index=False)
group_means.to_csv("advanced_group_comparisons.csv", index=False)

summary = {
    "n_participants": int(len(df)),
    "n_ai": int((df["condition"] == "AI").sum()),
    "n_human": int((df["condition"] == "Human").sum()),
    "text_feature_condition_accuracy_leave_one_out": None if pd.isna(condition_accuracy) else float(condition_accuracy),
    "text_feature_donation_mae_leave_one_out": None if pd.isna(donation_mae) else float(donation_mae),
    "embedding_condition_accuracy_leave_one_out": None if pd.isna(embedding_condition_accuracy) else float(embedding_condition_accuracy),
    "embedding_donation_mae_leave_one_out": None if pd.isna(embedding_donation_mae) else float(embedding_donation_mae),
    "usable_features": usable_features
}
with open("advanced_analysis_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nSaved files:")
print("- advanced_participant_features_and_predictions.csv")
print("- advanced_group_comparisons.csv")
print("- advanced_analysis_summary.json")
print("\nSummary:")
print(json.dumps(summary, indent=2))
