"""Task-specific scoring helpers used by the K-state benchmark notebook."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

NLI_CLASSES = ["Entailment", "Contradiction", "NotMentioned"]

def _positive_f1(rows):
    return float(f1_score(
        rows["gold_label"], rows["prediction_label"],
        labels=["Yes"], average="macro", zero_division=0,
    ))

def _primary_quality(name, data):
    if name == "jigsaw":
        values = []
        for _, qrows in data.groupby("question_id"):
            y_true = (qrows["gold_label"] == "Yes").astype(int)
            y_score = qrows["probabilities_json"].map(
                lambda x: json.loads(x)["Yes"]
            )
            values.append(
                float(roc_auc_score(y_true, y_score))
                if y_true.nunique() == 2 else float("nan")
            )
        return "mean_label_roc_auc", float(np.nanmean(values))
    if name in ("daily_dialog", "multirc"):
        return ("mean_label_f1" if name == "daily_dialog" else "f1a",
                _positive_f1(data))
    return "macro_f1", float(f1_score(
        data["gold_label"], data["prediction_label"],
        labels=NLI_CLASSES, average="macro", zero_division=0,
    ))

def summarize_run(predictions, baselines):
    summaries, per_question = [], []
    for (name, repeat_id), data in predictions.groupby(["benchmark", "repeat_id"]):
        baseline_mode = baselines[name]
        baseline = data[data["k_mode"] == baseline_mode].set_index(
            ["document_id", "question_id"]
        ).sort_index()
        for mode, group in data.groupby("k_mode"):
            current = group.set_index(
                ["document_id", "question_id"]
            ).sort_index()
            if not current.index.equals(baseline.index):
                raise AssertionError(
                    name + "/" + mode + " is not paired with its independent baseline"
                )
            question_key = "question_group_id" if name == "multirc" else "question_id"
            current_per_question = []
            for qid, qrows in group.groupby(question_key):
                row = {
                    "benchmark": name, "repeat_id": int(repeat_id),
                    "k_mode": mode, "question_id": qid, "samples": len(qrows),
                    "accuracy": float(accuracy_score(
                        qrows["gold_label"], qrows["prediction_label"]
                    )),
                }
                if name == "contract_nli":
                    row["macro_f1"] = float(f1_score(
                        qrows["gold_label"], qrows["prediction_label"],
                        labels=NLI_CLASSES, average="macro", zero_division=0,
                    ))
                else:
                    row["positive_f1"] = _positive_f1(qrows)
                if name == "jigsaw":
                    y_true = (qrows["gold_label"] == "Yes").astype(int)
                    y_score = qrows["probabilities_json"].map(
                        lambda x: json.loads(x)["Yes"]
                    )
                    row["roc_auc"] = (
                        float(roc_auc_score(y_true, y_score))
                        if y_true.nunique() == 2 else float("nan")
                    )
                if name == "multirc":
                    row["exact_match"] = float(
                        (qrows["gold_label"] == qrows["prediction_label"]).all()
                    )
                per_question.append(row)
                current_per_question.append(row)

            doc_acc = current.assign(
                _correct=(current["prediction_label"] == current["gold_label"]).astype(float)
            ).groupby(level=0)["_correct"].mean()
            base_acc = baseline.assign(
                _correct=(baseline["prediction_label"] == baseline["gold_label"]).astype(float)
            ).groupby(level=0)["_correct"].mean()
            paired = (doc_acc - base_acc).sort_index().to_numpy()
            metric_name, primary_score = _primary_quality(name, group)
            if name == "contract_nli":
                macro_f1 = primary_score
                macro_question_f1 = float(np.mean([r["macro_f1"] for r in current_per_question]))
            else:
                macro_f1 = _positive_f1(group)
                macro_question_f1 = float(np.mean([r.get("positive_f1", float("nan"))
                                                   for r in current_per_question]))
            summary = {
                "benchmark": name, "repeat_id": int(repeat_id), "k_mode": mode,
                "k": float(group.groupby("document_id")["k"].first().mean()),
                "documents": int(group["document_id"].nunique()),
                "decisions": len(group),
                "primary_metric": metric_name,
                "primary_score": float(primary_score),
                "accuracy": float(accuracy_score(
                    current["gold_label"], current["prediction_label"]
                )),
                "micro_f1": float(f1_score(
                    current["gold_label"], current["prediction_label"],
                    average="micro", zero_division=0,
                )),
                "macro_f1": float(macro_f1),
                "macro_question_f1": float(macro_question_f1),
                "f1a": float(_positive_f1(group)) if name == "multirc" else float("nan"),
                "em_q": (
                    float(group.groupby("question_group_id").apply(
                        lambda q: (q["gold_label"] == q["prediction_label"]).all()
                    ).mean()) if name == "multirc" else float("nan")
                ),
                "mean_label_roc_auc": (
                    float(primary_score) if name == "jigsaw" else float("nan")
                ),
                "agreement_with_independent": float(
                    (current["prediction_label"] == baseline["prediction_label"]).mean()
                ),
                "accuracy_delta_vs_independent": float(paired.mean()),
                "mean_questions_per_document": float(
                    group.groupby("document_id")["question_id"].nunique().mean()
                ),
                "mean_k_fraction_of_questions": float(
                    (group.groupby("document_id")["k"].first()
                     / group.groupby("document_id")["num_questions"].first()).mean()
                ),
                "mean_decisions_per_state_encoding": float(
                    group.groupby("document_id").first()["decisions_per_state_encoding"].mean()
                ),
            }
            summaries.append(summary)
    return pd.DataFrame(summaries), pd.DataFrame(per_question)
