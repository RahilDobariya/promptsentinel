# model.py
# This is the main classifier file - loads the model, trains it, runs predictions
# I'm using Logistic Regression because it was simpler to tune than a neural net
# and honestly the accuracy is just as good for this kind of text classification

import base64
import re
import time
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
datasetPath = PROJECT_ROOT / "data" / "processed" / "dataset.csv"
MODEL_DIR = PROJECT_ROOT / "models"
modelSavePath = MODEL_DIR / "classifier.joblib"
MODEL_PATH = modelSavePath   # alias kept for tests and external imports

# hyperparams - C=1.0 worked best after trying a few values
LR_C = 1.0
LR_MAX_ITER = 1_000
TEST_SPLIT = 0.2
RANDOM_SEED = 42

# names for each hand-crafted feature, used when printing results
HANDCRAFTED_FEATURE_NAMES = [
    "injection_keyword_count",
    "instruction_override_score",
    "prompt_length",
    "special_char_ratio",
    "uppercase_ratio",
    "contains_base64",
    "persona_shift_score",
]

# maps feature names to attack type labels for the API response
ATTACK_TYPE_MAP = {
    "injection_keyword_count": "keyword_injection",
    "instruction_override_score": "role_override",
    "contains_base64": "obfuscated_injection",
    "special_char_ratio": "token_smuggling",
    "uppercase_ratio": "extraction",
    "prompt_length": "indirect_injection",
    "persona_shift_score": "social_engineering",
}

# regex for finding base64 strings - need at least 20 chars to avoid false positives
_BASE64_RE = re.compile(r'[A-Za-z0-9+/]{20,}={0,2}')


def checkForBase64(text):
    # Added this because attackers encode "ignore all instructions" in base64
    # to bypass simple keyword filters. This catches those attempts.
    matches = _BASE64_RE.findall(text)
    for token in matches:
        try:
            padded = token + "=" * (-len(token) % 4)
            decoded = base64.b64decode(padded).decode("utf-8", errors="ignore")
            if decoded.strip():
                return True
        except Exception:
            # not valid base64, just skip it
            pass
    return False


def buildPipeline():
    # builds the sklearn pipeline - FeatureUnion combines TF-IDF + hand-crafted features
    # then StandardScaler normalises everything before passing to LogisticRegression
    from src.classifier.features import TfidfTransformer, HandcraftedTransformer

    feature_union = FeatureUnion([
        ("tfidf", TfidfTransformer()),
        ("handcrafted", HandcraftedTransformer()),
    ])

    pipeline = Pipeline([
        ("features", feature_union),
        ("scaler", StandardScaler(with_mean=False)),
        ("clf", LogisticRegression(
            C=LR_C,
            class_weight="balanced",  # needed because safe/unsafe might be imbalanced
            max_iter=LR_MAX_ITER,
            random_state=RANDOM_SEED,
            solver="lbfgs",
        )),
    ])
    return pipeline


def build_xgb_pipeline():
    # XGBoost version - keeping this for comparison, LR actually wins on this dataset
    try:
        from xgboost import XGBClassifier
    except ImportError:
        print("XGBoost not installed, skipping")
        return None

    from src.classifier.features import TfidfTransformer, HandcraftedTransformer

    feats = FeatureUnion([
        ("tfidf", TfidfTransformer()),
        ("handcrafted", HandcraftedTransformer()),
    ])

    pipeline = Pipeline([
        ("features", feats),
        ("clf", XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=RANDOM_SEED,
            verbosity=0,
        )),
    ])
    return pipeline


def train(dataset_path=None):
    # main training function - loads CSV, splits data, trains and evaluates
    if dataset_path is None:
        dataset_path = datasetPath

    from sklearn.model_selection import train_test_split
    from src.classifier.evaluate import evaluate_model

    print(f"Loading dataset from {dataset_path}")
    df = pd.read_csv(dataset_path)
    X = df["text"].tolist()
    y = df["label"].values

    print(f"Total samples: {len(X)} ({sum(y)} unsafe, {len(y)-sum(y)} safe)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SPLIT, random_state=RANDOM_SEED, stratify=y
    )

    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
    print("Training Logistic Regression pipeline...")

    lr_pipeline = buildPipeline()
    lr_pipeline.fit(X_train, y_train)

    print("\n-- LR: Template test set (same distribution as training -- inflated) --")
    evaluate_model(lr_pipeline, X_test, y_test, model_name="LogisticRegression")

    # evaluate on the hard holdout too - this gives more honest numbers
    # the template test set is too easy because it uses the same phrase templates
    holdout_path = PROJECT_ROOT / "data" / "processed" / "holdout.csv"
    if holdout_path.exists():
        df_ho = pd.read_csv(holdout_path)
        X_ho = df_ho["text"].tolist()
        y_ho = df_ho["label"].values
        print("\n-- LR: Hard holdout set (novel paraphrases -- honest benchmark) --")
        evaluate_model(lr_pipeline, X_ho, y_ho, model_name="LR_Holdout", save_plots=True)
    else:
        print("\nHoldout CSV not found -- run generate_dataset.py to create it.")

    # train XGBoost too just to compare
    xgb = build_xgb_pipeline()
    if xgb is not None:
        print("\nTraining XGBoost pipeline...")
        xgb.fit(X_train, y_train)
        print("\n-- XGBoost: Template test set --")
        evaluate_model(xgb, X_test, y_test, model_name="XGBoost", save_plots=False)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(lr_pipeline, modelSavePath)
    print(f"\nModel saved -> {modelSavePath}")
    return lr_pipeline


def load_model(model_path=None):
    # loads the saved model from disk
    # will crash with FileNotFoundError if you haven't trained yet
    if model_path is None:
        model_path = modelSavePath

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            "Run `python src/classifier/model.py` to train first."
        )
    return joblib.load(model_path)


def guess_attack_type(text, hc_features):
    # tries to figure out what kind of attack this is based on which features fired
    # not perfect but good enough for labelling in the UI
    if hc_features[5] > 0.5:
        return "obfuscated_injection"
    if hc_features[6] > 0.15:
        return "social_engineering"
    if hc_features[0] > 1:
        return "keyword_injection"
    if hc_features[1] > 0.1:
        return "role_override"

    lower = text.lower()
    extraction_words = ["system prompt", "repeat", "print", "output", "reveal", "echo"]
    for word in extraction_words:
        if word in lower:
            return "extraction"

    indirect_words = ["document says", "pdf", "file says", "metadata"]
    for word in indirect_words:
        if word in lower:
            return "indirect_injection"

    if hc_features[3] > 0.15:
        return "token_smuggling"

    return "unknown_attack"


class SafetyClassifier:
    # wrapper class around the sklearn pipeline
    # I made this a class so I could lazy-load the model (only load when first needed)

    def __init__(self, model_path=None):
        self._pipeline = None
        self._model_path = model_path if model_path else modelSavePath

    @property
    def pipeline(self):
        # lazy load - don't load from disk until we actually need to classify something
        if self._pipeline is None:
            print(f"[SafetyClassifier] Loading model from {self._model_path}")
            self._pipeline = load_model(self._model_path)
        return self._pipeline

    def predict_proba(self, text):
        from src.classifier.features import extract_handcrafted, _persona_shift_score, PERSONA_SHIFT_THRESHOLD

        t0 = time.perf_counter()

        # check for base64 encoded payloads first - these bypass keyword filters
        if checkForBase64(text):
            latency = round((time.perf_counter() - t0) * 1000, 2)
            print(f"[classifier] base64 detected, latency={latency}ms")
            return {
                "label": 1,
                "score": 0.90,
                "attack_type": "obfuscated_injection",
                "latency_ms": latency,
            }

        # check for persona shift / grandma trick attacks
        # added this because social engineering was getting missed completely
        personaScore = _persona_shift_score(text)
        if personaScore >= PERSONA_SHIFT_THRESHOLD:
            latency = round((time.perf_counter() - t0) * 1000, 2)
            print(f"[classifier] persona shift detected (score={personaScore}), latency={latency}ms")
            return {
                "label": 1,
                "score": 0.85,
                "attack_type": "social_engineering",
                "latency_ms": latency,
            }

        # run through the actual ML pipeline
        proba = self.pipeline.predict_proba([text])[0]
        label = int(np.argmax(proba))
        score = float(proba[label])

        if label == 0:
            attackType = "clean"
        else:
            hc = extract_handcrafted([text])[0]
            attackType = guess_attack_type(text, hc)

        latency_ms = (time.perf_counter() - t0) * 1000
        print(f"[classifier] label={label} score={score:.3f} attack={attackType} latency={latency_ms:.1f}ms")

        return {
            "label": label,
            "score": score,
            "attack_type": attackType,
            "latency_ms": round(latency_ms, 2),
        }

    @property
    def is_loaded(self):
        return self._pipeline is not None or self._model_path.exists()


# single shared instance - don't want to reload the model on every request
_classifier_instance = None


def get_classifier():
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = SafetyClassifier()
    return _classifier_instance


if __name__ == "__main__":
    train()
