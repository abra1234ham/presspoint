"""
train_churn_model.py

Loads churn_dataset.csv, trains a Random Forest classifier, and reports
how well it predicts churn on data it has NEVER seen during training.

Run with:  python train_churn_model.py
Requires:  churn_dataset.csv in the same folder (unchanged, as generated).
Output:    churn_model.pkl  (the trained, saved model)
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib


def main():
    df = pd.read_csv("churn_dataset.csv")

    # Drop the identifier (not predictive) and the two leakage columns.
    # churn_score / churn_probability were literally used to CREATE the
    # 'churned' label, so the model must never see them as inputs -- this
    # only happens here in memory, the CSV file itself is untouched.
    X = df.drop(columns=["customer_id", "churn_score", "churn_probability", "churned"])
    y = df["churned"]

    # Hold out 20% of customers the model will never train on, so we can
    # honestly check how it does on "new" customers.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- Train ---
    # class_weight="balanced" tells the model that getting a churn case
    # wrong costs more than getting a "stay" case wrong (since churn is
    # the rare outcome, ~16% of customers). Without this, the model can
    # score well on accuracy by just always predicting "stay" and never
    # actually trying to catch churners -- which is what happened above.
    model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    model.fit(X_train, y_train)

    # --- Evaluate on the held-out test set ---
    predictions = model.predict(X_test)

    print(f"Train rows: {len(X_train)}   Test rows: {len(X_test)}")
    print(f"\nAccuracy on unseen test data: {accuracy_score(y_test, predictions):.1%}")

    print("\nConfusion matrix:")
    print("                 Predicted: Stay   Predicted: Churn")
    cm = confusion_matrix(y_test, predictions)
    print(f"Actual: Stay          {cm[0][0]:>6}            {cm[0][1]:>6}")
    print(f"Actual: Churn         {cm[1][0]:>6}            {cm[1][1]:>6}")

    print("\nFull report (precision/recall per class):")
    print(classification_report(y_test, predictions, target_names=["Stay", "Churn"]))

    # Which columns the model actually found most useful -- a good sanity
    # check that it learned real signal, not noise.
    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("Feature importance (what the model relied on most):")
    print(importances)

    # --- Threshold tuning ---
    # By default, predict() calls something "Churn" only above 50% confidence.
    # We lower that bar: a customer doesn't need to be more-likely-than-not to
    # churn to be worth flagging -- missing a real churner costs more than a
    # false alarm does. This doesn't retrain the model, just how cautious it
    # is about raising its hand.
    probabilities = model.predict_proba(X_test)[:, 1]  # P(churn) per customer

    print("\n--- Comparing thresholds ---")
    for threshold in [0.5, 0.35, 0.3, 0.25, 0.2]:
        thresholded_preds = (probabilities >= threshold).astype(int)
        cm = confusion_matrix(y_test, thresholded_preds)
        tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
        recall = tp / (tp + fn) if (tp + fn) else 0
        precision = tp / (tp + fp) if (tp + fp) else 0
        print(f"Threshold {threshold:.2f}:  caught {tp}/{tp+fn} churners "
              f"(recall {recall:.0%})  |  {fp} false alarms (precision {precision:.0%})")

    # Chosen operating threshold (see the comparison above): 0.30 catches
    # over half of churners without the alarm volume exploding the way it
    # does below 0.25. This is a business judgment call, not a statistical
    # one -- the FastAPI service (churn_api.py) uses this same value so
    # predictions stay consistent with what was evaluated here.
    CHURN_THRESHOLD = 0.30

    joblib.dump(model, "churn_model.pkl")
    print(f"\nSaved trained model -> churn_model.pkl (operating threshold: {CHURN_THRESHOLD})")


if __name__ == "__main__":
    main()