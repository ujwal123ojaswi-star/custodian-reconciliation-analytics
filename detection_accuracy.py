"""
Detection-accuracy metric for the core reconciliation engine: precision and
recall of reconciliation.py's independent merge-based exception detection
against the actual known-injected-break answer key
(data/injected_breaks_ground_truth.csv, written by generate_data.py at
generation time from the same `assigned` array that decided which positions
would get a break -- not reverse-engineered from the output).

The base project's own validation only proved internal consistency (merge-
detected exceptions == open break-tracking log, 0 mismatches) -- that
catches a break log/position-matching disagreement, but it can't catch a
case where the *injection* itself produced a difference too small for the
matching engine's own tolerances to classify as a break (e.g. two day-count
conventions happening to produce nearly identical accrued interest on a given
date). This script checks against the actual injection, not against the
engine's own downstream log, so a gap here would be a real detection miss
that the base project's cross-check could never surface.
"""
import json

import pandas as pd

with open("output/analysis_results.json") as f:
    results = json.load(f)

ground_truth = pd.read_csv("data/injected_breaks_ground_truth.csv")
exception_detail = pd.DataFrame(results["exceptionDetail"])
detected_ids = set(exception_detail["position_id"]) if len(exception_detail) else set()

ground_truth["detected"] = ground_truth["position_id"].isin(detected_ids)

tp = int((ground_truth["is_injected_exception"] & ground_truth["detected"]).sum())
fp = int((~ground_truth["is_injected_exception"] & ground_truth["detected"]).sum())
fn = int((ground_truth["is_injected_exception"] & ~ground_truth["detected"]).sum())
tn = int((~ground_truth["is_injected_exception"] & ~ground_truth["detected"]).sum())

precision = tp / (tp + fp) if (tp + fp) else 0.0
recall = tp / (tp + fn) if (tp + fn) else 0.0
f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
accuracy = (tp + tn) / len(ground_truth)

n_injected = int(ground_truth["is_injected_exception"].sum())

# ---- Root-cause classification accuracy (secondary, more granular metric) --
# Among positions correctly detected as an exception, does the engine's
# classify() assign the *same* break_type the generator actually injected?
detail_by_pos = exception_detail.set_index("position_id")["exception_type"] if len(exception_detail) else pd.Series(dtype=object)
gt_detected = ground_truth[ground_truth["detected"] & ground_truth["is_injected_exception"]].copy()
gt_detected["classified_as"] = gt_detected["position_id"].map(detail_by_pos)
gt_detected["type_match"] = gt_detected["classified_as"] == gt_detected["injected_break_type"]
root_cause_accuracy = float(gt_detected["type_match"].mean()) if len(gt_detected) else 0.0

false_negatives = ground_truth[ground_truth["is_injected_exception"] & ~ground_truth["detected"]]
false_positives = ground_truth[~ground_truth["is_injected_exception"] & ground_truth["detected"]]
type_mismatches = gt_detected[~gt_detected["type_match"]]

detection_results = {
    "groundTruthTotalPositions": int(len(ground_truth)),
    "groundTruthInjectedExceptions": n_injected,
    "confusionMatrix": {"truePositives": tp, "falsePositives": fp, "falseNegatives": fn, "trueNegatives": tn},
    "precision": round(precision, 4),
    "recall": round(recall, 4),
    "f1": round(f1, 4),
    "accuracy": round(accuracy, 4),
    "rootCauseClassificationAccuracy": round(root_cause_accuracy, 4),
    "rootCauseClassificationSampleSize": int(len(gt_detected)),
    "falseNegativeDetail": false_negatives[["position_id", "injected_break_type"]].to_dict(orient="records"),
    "falsePositiveDetail": false_positives[["position_id", "injected_break_type"]].to_dict(orient="records"),
    "typeMismatchDetail": type_mismatches[["position_id", "injected_break_type", "classified_as"]].to_dict(orient="records"),
}

with open("output/detection_accuracy_results.json", "w") as f:
    json.dump(detection_results, f, indent=2, default=str)

print("=== Reconciliation Engine Detection Accuracy vs. Injected-Break Ground Truth ===")
print(f"  Ground truth: {n_injected} of {len(ground_truth)} positions actually had a break injected")
print(f"  Confusion matrix: TP={tp} FP={fp} FN={fn} TN={tn}")
print(f"  Precision: {precision * 100:.2f}%   Recall: {recall * 100:.2f}%   F1: {f1:.4f}   Accuracy: {accuracy * 100:.2f}%")
print(f"  Root-cause classification accuracy (of {len(gt_detected)} detected true positives): {root_cause_accuracy * 100:.2f}%")
if len(false_negatives):
    print("  False negatives (injected but not detected):")
    for _, r in false_negatives.iterrows():
        print(f"    {r['position_id']}: injected as {r['injected_break_type']}")
if len(type_mismatches):
    print("  Root-cause type mismatches:")
    for _, r in type_mismatches.iterrows():
        print(f"    {r['position_id']}: injected {r['injected_break_type']}, classified as {r['classified_as']}")
print()
print("Saved output/detection_accuracy_results.json")
