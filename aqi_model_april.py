"""Train and evaluate an AQI category classifier on the April Siliguri CSV.

Run from the project folder:
    python aqi_model_april.py

An alternate CSV can be supplied with --input. Artifacts are written to
outputs/aqi_april_run by default.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Keep the project's Python dependencies local to this folder when installed.
sys.path.insert(0, str(Path(__file__).parent / ".aqi_python_packages"))

import joblib
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FEATURES = ["PM2.5", "PM10", "NO2", "NH3", "CO", "SO2", "O3"]
TARGET = "AQI_Bucket"


def default_input_path() -> Path:
    filename = "Siliguri_AQI_2025_Sheet - April.csv"
    candidates = [
        Path(__file__).parent / filename,
        Path.home() / "Downloads" / filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find {filename}. Put it beside this script or pass --input PATH."
    )


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, na_values=["-"])
    required = {"DATE", "TIME", *FEATURES, "AQI", TARGET}
    missing_columns = sorted(required.difference(df.columns))
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {missing_columns}")

    # The source records a date once per day, then leaves it blank for later hours.
    df["DATE"] = pd.to_datetime(df["DATE"], format="%d/%m/%Y", errors="coerce").ffill()
    df["TIMESTAMP"] = pd.to_datetime(
        df["DATE"].dt.strftime("%Y-%m-%d") + " " + df["TIME"].astype("string"),
        format="%Y-%m-%d %I:%M %p",
        errors="coerce",
    )
    for column in [*FEATURES, "AQI"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["TIMESTAMP", *FEATURES, TARGET]).copy()
    df[TARGET] = df[TARGET].astype(str).str.strip()
    df = df[df[TARGET].ne("")].sort_values("TIMESTAMP").reset_index(drop=True)
    if df.empty:
        raise ValueError("No usable rows remain after parsing dates and removing missing values.")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=None, help="Path to the April CSV")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent / "outputs" / "aqi_april_run",
        help="Folder for model and evaluation files",
    )
    args = parser.parse_args()

    input_path = args.input or default_input_path()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(input_path)
    split_at = int(len(df) * 0.8)
    if split_at < 2 or split_at >= len(df):
        raise ValueError("Need more complete rows to make a chronological 80/20 split.")

    # Keep the final 20% of time for evaluation; don't randomly mix future rows into training.
    train_df = df.iloc[:split_at]
    test_df = df.iloc[split_at:]
    X_train, y_train = train_df[FEATURES], train_df[TARGET]
    X_test, y_test = test_df[FEATURES], test_df[TARGET]
    labels = sorted(df[TARGET].unique())

    models = {
        "Logistic Regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced"),
        ),
        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1
            ),
        ),
        "Extra Trees": make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(
                n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1
            ),
        ),
        "Gradient Boosting": make_pipeline(
            SimpleImputer(strategy="median"),
            GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, random_state=42),
        ),
    }

    results = []
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        prediction = model.predict(X_test)
        results.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, prediction),
                "macro_f1": f1_score(y_test, prediction, average="macro", zero_division=0),
            }
        )
        fitted[name] = (model, prediction)

    scores = pd.DataFrame(results).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    best_name = scores.loc[0, "model"]
    best_model, best_prediction = fitted[best_name]
    scores.to_csv(output_dir / "model_comparison.csv", index=False)

    report = classification_report(
        y_test, best_prediction, labels=labels, output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(output_dir / "best_model_classification_report.csv")

    predictions = test_df[["TIMESTAMP", "AQI", TARGET]].copy()
    predictions["predicted_AQI_Bucket"] = best_prediction
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    joblib.dump(best_model, output_dir / "aqi_category_model.joblib")

    cm = confusion_matrix(y_test, best_prediction, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(output_dir / "confusion_matrix.csv")

    summary = [
        f"Input: {input_path}",
        f"Usable complete rows: {len(df)}",
        f"Date range: {df['TIMESTAMP'].min()} to {df['TIMESTAMP'].max()}",
        f"Training rows: {len(train_df)}",
        f"Chronological test rows: {len(test_df)}",
        f"AQI categories: {', '.join(labels)}",
        f"Selected model by macro F1: {best_name}",
        f"Test accuracy: {accuracy_score(y_test, best_prediction):.3f}",
        f"Test macro F1: {f1_score(y_test, best_prediction, average='macro', zero_division=0):.3f}",
        "Task: classify AQI category from same-hour pollutant readings; this is not a next-hour forecast.",
    ]
    (output_dir / "run_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")

    print("\n".join(summary))
    print("\nModel comparison (sorted by macro F1):")
    print(scores.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"\nArtifacts saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
