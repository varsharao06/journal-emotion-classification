"""Reproduce the two-output Colab forest and evaluate it without shared IDs or text."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

TRAIN = Path("data/Sample_arvyax_reflective_dataset.xlsx")
TEST = Path("data/arvyax_test_inputs_120.xlsx")
NUM = ["duration_min", "sleep_hours", "energy_level", "stress_level"]
TEXT = "journal_text"
STATE = "emotional_state"
LABELS = ["calm", "focused", "mixed", "neutral", "overwhelmed", "restless"]
RULES = {
    "overwhelmed": ("breathing", "now"),
    "restless": ("short_walk", "within_15_min"),
    "focused": ("deep_work", "now"),
    "calm": ("journaling", "later_today"),
    "neutral": ("rest", "tonight"),
    "mixed": ("meditation", "within_15_min"),
}
LIMIT = 0.40


def read(path, labeled=False):
    df = pd.read_excel(path, sheet_name=0)
    required = {"id", TEXT, *NUM}
    if labeled:
        required.update([STATE, "intensity"])
    if not required <= set(df):
        raise ValueError(f"Missing columns: {sorted(required - set(df))}")
    if df["id"].isna().any() or df[TEXT].fillna("").str.strip().eq("").any():
        raise ValueError("A record ID and reflection are required")
    for name in NUM:
        df[name] = pd.to_numeric(df[name], errors="raise")
    if labeled and (set(df[STATE]) != set(LABELS) or
                    not df.intensity.isin(range(1, 6)).all()):
        raise ValueError("Expected six states and intensities 1–5")
    return df


def normalized(df):
    return df[TEXT].str.casefold().str.replace(r"\W+", " ", regex=True).str.strip()


def groups(df):
    """Connect rows sharing an ID or normalized reflection, including transitive links."""
    parent = list(range(len(df)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for column in (df["id"], normalized(df)):
        first = {}
        for i, val in enumerate(column):
            parent[find(i)] = find(first.setdefault(val, i))
    return np.array([find(i) for i in range(len(df))])


def folds(df):
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    return list(splitter.split(df, df[STATE], groups(df)))


def fit(df, text_only=False):
    transform = [("text", TfidfVectorizer(max_features=500), TEXT)]
    if not text_only:
        transform.append(("context", SimpleImputer(strategy="median"), NUM))
    model = make_pipeline(ColumnTransformer(transform),
                          RandomForestClassifier(n_estimators=100, random_state=42))
    encoded = pd.Categorical(df[STATE], categories=LABELS).codes
    return model.fit(df, np.column_stack([encoded, df.intensity.astype(int)]))


def predict(model, frame):
    pred = model.predict(frame)
    scores = model.predict_proba(frame)[0].max(axis=1)
    return np.array(LABELS)[pred[:, 0].astype(int)], pred[:, 1].astype(int), scores


def batch(model, frame):
    state, intensity, score = predict(model, frame)
    return pd.DataFrame(dict(id=frame.id.to_numpy(), predicted_state=state,
                             predicted_intensity=intensity, confidence=score.round(2),
                             uncertain_flag=(score < LIMIT).astype(int),
                             what_to_do=[RULES[s][0] for s in state],
                             when_to_do=[RULES[s][1] for s in state]))


def measures(df, state, intensity):
    return dict(accuracy=float(accuracy_score(df[STATE], state)),
                macro_f1=float(f1_score(df[STATE], state, labels=LABELS,
                                        average="macro", zero_division=0)),
                mae=float(mean_absolute_error(df.intensity, intensity)))


def evaluate(df):
    n = len(df)
    result = dict(n=n, unique_ids=int(df.id.nunique()), texts=int(normalized(df).nunique()),
                  groups=int(np.unique(groups(df)).size), labels=LABELS,
                  missing_sleep=int(df.sleep_hours.isna().sum()),
                  counts=df[STATE].value_counts().to_dict(), folds=[], curve=[])
    outs = {name: (np.empty(n, dtype=object), np.zeros(n, dtype=int))
            for name in ("baseline", "text", "combined")}
    score = np.zeros(n)
    sizes = (0.25, 0.50, 0.75, 1.0)
    history = []
    for fold_id, (a, b) in enumerate(folds(df)):
        train, valid = df.iloc[a], df.iloc[b]
        assert set(train.id).isdisjoint(valid.id)
        assert set(normalized(train)).isdisjoint(normalized(valid))
        outs["baseline"][0][b] = train[STATE].mode().iloc[0]
        outs["baseline"][1][b] = int(train.intensity.median())
        text, level, _ = predict(fit(train, True), valid)
        outs["text"][0][b], outs["text"][1][b] = text, level
        order = np.random.default_rng(42 + fold_id).permutation(a)
        curve = []
        for share in sizes:
            subset = train if share == 1 else df.iloc[order[:int(share * len(a))]]
            model = fit(subset)
            state, intensity, prob = predict(model, valid)
            curve.append([len(subset), accuracy_score(subset[STATE], predict(model, subset)[0]),
                          accuracy_score(valid[STATE], state)])
        history.append(curve)
        outs["combined"][0][b], outs["combined"][1][b], score[b] = state, intensity, prob
        result["folds"].append(dict(train=len(a), validation=len(b),
                                    **measures(valid, state, intensity)))
    result["curve"] = np.mean(history, axis=0).tolist()
    for k, (state, intensity) in outs.items():
        result[k] = measures(df, state, intensity)
    state = outs["combined"][0]
    result["matrix"] = confusion_matrix(df[STATE], state, labels=LABELS).tolist()
    result["correct"] = int(np.sum(state == df[STATE]))
    result["thresholds"] = []
    for pct in range(0, 101):
        keep = score >= pct / 100
        correct = int(np.sum((state == df[STATE]) & keep))
        result["thresholds"].append([int(keep.sum()), correct])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", action="store_true", help="Also create a private CSV")
    args = parser.parse_args()
    df = read(TRAIN, True)
    report = evaluate(df)
    out = Path("runs")
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["combined"])
    if args.predict:
        inputs = read(TEST)
        results = batch(fit(df), inputs)
        results.to_csv(out / "predictions.csv", index=False)
        print(len(inputs), "predictions written locally. No target labels available.")


if __name__ == "__main__":
    main()
