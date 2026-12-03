
import argparse
import os
from pathlib import Path

import pandas as pd
from extractor import extract_from_path


FIELDS = {
    "Aggrement Value": "agreement_value",
    "Aggrement Start Date": "start_date",
    "Aggrement End Date": "end_date",
    "Renewal Notice (Days)": "renewal_notice_days",
    "Party One": "party_one",
    "Party Two": "party_two",
}
FIELD_LABELS = {
    "Aggrement Value": "Agreement Value",
    "Aggrement Start Date": "Agreement Start Date",
    "Aggrement End Date": "Agreement End Date",
    "Renewal Notice (Days)": "Renewal Notice (Days)",
    "Party One": "Party One",
    "Party Two": "Party Two",
}
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs"


def norm(x):
    
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return ""
    s = str(x).strip().lower()
    if s.endswith(".0"):
        s = s[:-2]
    return " ".join(s.split())


def field_recall(predictions, column):
    true_values = predictions[column + " (true)"].map(norm)
    pred_values = predictions[column + " (pred)"].map(norm)

    has_ground_truth = true_values.ne("")
    true_positives = int((has_ground_truth & true_values.eq(pred_values)).sum())
    false_negatives = int((has_ground_truth & ~true_values.eq(pred_values)).sum())
    total = true_positives + false_negatives
    recall = true_positives / total if total else 0.0
    return true_positives, false_negatives, total, recall


def find_file(folder, stem):
    for f in os.listdir(folder):
        if os.path.splitext(f)[0] == stem:
            return Path(folder) / f
    return None


def evaluate_split(split="test"):
  
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")

    truth = pd.read_csv(DATA_DIR / f"{split}.csv")
    folder = DATA_DIR / split
    rows = []

    for _, row in truth.iterrows():
        path = find_file(folder, row["File Name"])
        if path is None:
            raise FileNotFoundError(f"No document found for {row['File Name']}")
        try:
            pred = extract_from_path(str(path))
        except Exception as exc:
            raise RuntimeError(f"Failed to evaluate {row['File Name']}: {exc}") from exc

        result_row = {"File Name": row["File Name"]}
        for column, key in FIELDS.items():
            result_row[column + " (pred)"] = pred.get(key)
            result_row[column + " (true)"] = row[column]
            result_row[column + " ok"] = norm(pred.get(key)) == norm(row[column])
        rows.append(result_row)

    if not rows:
        raise ValueError(f"No documents found in the {split} split")

    predictions = pd.DataFrame(rows)
    metric_rows = []
    for column in FIELDS:
        true_positives, false_negatives, total, recall = field_recall(predictions, column)
        metric_rows.append(
            {
                "Field": FIELD_LABELS[column],
                "Correct": true_positives,
                "Missed": false_negatives,
                "Total": total,
                "Recall": f"{recall:.2%}",
            }
        )
    metrics = pd.DataFrame(metric_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(OUTPUT_DIR / f"{split}_predictions.csv", index=False)
    return predictions, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "test"])
    args = ap.parse_args()

    predictions, metrics = evaluate_split(args.split)
    print(f"\nPer-field recall on {args.split} ({len(predictions)} documents)")
    for _, metric in metrics.iterrows():
        print(f"  {metric['Field']:25s} {metric['Correct']}/{metric['Total']} = {metric['Recall']}")
    print(f"\nPredictions saved to {OUTPUT_DIR / f'{args.split}_predictions.csv'}")


if __name__ == "__main__":
    main()
