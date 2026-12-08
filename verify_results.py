"""Verify the archived four-model benchmark without retraining."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parent
meta = pd.read_csv(ROOT / "metadata/Metadata.csv")
assert len(meta) == 1338 and meta.image_id.is_unique and meta.sha256.is_unique
assert meta.group_id.nunique() == 1331
ids = set(meta.image_id)
tests = {}
for fold in range(1, 6):
    split = pd.read_csv(ROOT / f"splits/Fold_{fold}.csv")
    assert len(split) == len(meta) and split.image_id.is_unique
    assert set(split.image_id) == ids
    assert set(split.partition) == {"train", "validation", "test"}
    assert split.groupby("group_id").partition.nunique().max() == 1
    linked = split.merge(meta, on="image_id", suffixes=("_split", "_meta"), validate="one_to_one")
    for field in ("relative_path", "class", "label_id", "sha256", "phash", "group_id"):
        assert (linked[f"{field}_split"] == linked[f"{field}_meta"]).all(), field
    tests[fold] = set(split.loc[split.partition == "test", "image_id"])
assert sum(map(len, tests.values())) == len(ids) and set.union(*tests.values()) == ids

pred = pd.read_csv(ROOT / "results/all_completed_test_predictions.csv")
record = pd.read_csv(ROOT / "results/fold_results.csv")
summary = pd.read_csv(ROOT / "results/complete_model_numeric_summary.csv").set_index("model")
assert len(record) == 20 and len(pred) == 4 * len(meta)
assert not pred.duplicated(["model", "image_id"]).any()
labels = list(range(7))
keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
models = list(summary.index)
assert set(pred.model) == set(models)
for model in models:
    actual = []
    for fold in range(1, 6):
        part = pred[(pred.model == model) & (pred.fold == fold)]
        assert set(part.image_id) == tests[fold]
        assert (part.true_id.to_numpy() == meta.set_index("image_id").loc[part.image_id, "label_id"].to_numpy()).all()
        y, p = part.true_id, part.pred_id
        vals = [accuracy_score(y, p)] + [fn(y, p, labels=labels, average="macro", zero_division=0) for fn in (precision_score, recall_score, f1_score)]
        row = record[(record.model == model) & (record.fold == fold)]
        assert len(row) == 1 and int(row.iloc[0].test_images) == len(part)
        np.testing.assert_allclose(vals, row.iloc[0][keys].astype(float).to_numpy(), rtol=0, atol=1e-12)
        actual.append(vals)
    actual = np.asarray(actual) * 100
    for i, key in enumerate(keys):
        np.testing.assert_allclose([actual[:, i].mean(), actual[:, i].std(ddof=1)],
            summary.loc[model, [f"{key}_mean_pct", f"{key}_sd_pct"]].to_numpy(dtype=float), rtol=0, atol=1e-10)
best = pred[pred.model == "ConvNeXt-Tiny"]
expected = pd.read_csv(ROOT / "results/best_model_confusion_matrix.csv", index_col=0).to_numpy()
np.testing.assert_array_equal(confusion_matrix(best.true_id, best.pred_id, labels=labels), expected)
print("Verified: 1,338 images; 1,331 groups; five group-disjoint folds; 20 run metrics; 5,352 predictions; all model summaries; pooled confusion matrix.")
