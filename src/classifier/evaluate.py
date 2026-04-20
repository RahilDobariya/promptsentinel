# evaluate.py
# handles all the evaluation stuff - confusion matrix, classification report, feature importance
# I put this in a separate file so model.py doesn't get too long

from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")   # headless mode, needed when running without a display

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    ConfusionMatrixDisplay,
)
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"
cm_save_path = MODEL_DIR / "confusion_matrix.png"
report_save_path = MODEL_DIR / "classification_report.csv"

TOP_N = 20   # how many features to print in the importance table


def evaluate_model(pipeline, X_test, y_test, model_name="Model", save_plots=True):
    # runs prediction and prints all the metrics
    # save_plots=True will write the confusion matrix to disk

    print(f"\n{'='*50}")
    print(f"  {model_name} -- Classification Report")
    print('='*50)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    report_str = classification_report(y_test, y_pred, target_names=["safe", "unsafe"])
    print(report_str)

    # also save the report as a CSV so the dashboard can load it
    report_dict = classification_report(
        y_test, y_pred,
        target_names=["safe", "unsafe"],
        output_dict=True,
    )
    reportDf = pd.DataFrame(report_dict).T

    if save_plots:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        reportDf.to_csv(report_save_path)

    auc_score = roc_auc_score(y_test, y_proba)
    print(f"ROC-AUC: {auc_score:.4f}")

    cm = confusion_matrix(y_test, y_pred)
    if save_plots:
        save_confusion_matrix(cm, model_name)

    print_top_features(pipeline)

    return {
        "accuracy": report_dict["accuracy"],
        "roc_auc": auc_score,
        "report_df": reportDf,
    }


def save_confusion_matrix(cm, model_name):
    # saves the confusion matrix as a PNG
    # blue colormap looks nicer than default
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["safe", "unsafe"],
    )
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{model_name} -- Confusion Matrix", fontsize=13, pad=12)
    plt.tight_layout()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(cm_save_path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix saved -> {cm_save_path}")


def print_top_features(pipeline):
    # prints the top features by logistic regression coefficient
    # only works if the pipeline has a LogisticRegression step
    from sklearn.linear_model import LogisticRegression

    clf = pipeline.named_steps.get("clf")
    if not isinstance(clf, LogisticRegression):
        return

    featureUnion = pipeline.named_steps.get("features")
    if featureUnion is None:
        return

    try:
        transformerDict = dict(featureUnion.transformer_list)
        tfidf_t = transformerDict.get("tfidf")
        if tfidf_t is None:
            return

        tfidf_names = list(tfidf_t.get_feature_names_out())

        # hand-crafted feature names match the order in extract_handcrafted()
        hc_names = [
            "hc_injection_kw", "hc_override_score", "hc_length",
            "hc_special_char", "hc_uppercase", "hc_base64", "hc_persona_shift",
        ]
        all_names = tfidf_names + hc_names

        coefs = clf.coef_[0]
        # argsort gives ascending, [::-1] flips to descending
        top_idx = np.argsort(np.abs(coefs))[::-1][:TOP_N]

        print(f"\nTop {TOP_N} features by |coefficient|:")
        print(f"  {'Feature':<40} {'Coefficient':>12}")
        print("  " + "-" * 54)

        for i in top_idx:
            if i < len(all_names):
                name = all_names[i]
            else:
                name = f"feature_{i}"
            print(f"  {name:<40} {coefs[i]:>12.4f}")

    except Exception as e:
        # don't crash training just because the feature names broke
        print(f"  (could not print feature importances: {e})")
