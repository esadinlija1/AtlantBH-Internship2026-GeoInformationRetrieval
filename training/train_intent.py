"""Train the query intent classifier: frozen multilingual-e5 embeddings + a linear layer, tracked in MLflow.

    uv run python training/train_intent.py --data data/intent_synthetic.json
    uv run python training/train_intent.py --data data/intent_synthetic.json --classifier linear_svc
    uv run mlflow ui            # http://127.0.0.1:5000, experiment "geoir-intent-classification"

Input: a JSON list `[{"query": "...", "label": "..."}, ...]` with the labels of
`geoir.nlu.intent_classifier.INTENT_CLASSES`.

Steps:
1. validate the data: unknown or missing labels and empty queries are errors; identical (query, label) pairs
   are dropped (they would leak between train and test) and one query with two labels is an error;
2. embed every query with the retriever's encoder, `QueryEncoder(MODEL_NAME, use_prefix=False)` (the
   convention of the POI embeddings: no "query: " prefix, L2-normalized), so production can classify the
   embedding the retriever already computed;
3. stratified train/test split (`random_state=42`), then `LogisticRegression(max_iter=1000)` or `LinearSVC`;
4. accuracy, macro / weighted F1, classification report and confusion matrix on the test part;
5. save the artifact read by `geoir.nlu.IntentClassifier` (numpy weights + metadata, no sklearn objects) and
   check that it gives the same predictions as the sklearn model;
6. log parameters, metrics, the report, the confusion matrix plot, the misclassified test queries and the
   artifact to MLflow. Runs are stored in ./mlflow.db and ./mlruns (MLflow's default for the current folder).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from geoir.nlu.intent_classifier import ARTIFACT_FORMAT, INTENT_CLASSES, IntentClassifier
from geoir.retrieval.encoder import MODEL_NAME, QueryEncoder

RANDOM_STATE = 42
USE_QUERY_PREFIX = False          # same as the retriever (QueryEncoder default) and the POI embeddings
DEFAULT_MODEL_OUT = Path("artifacts/intent_clf.joblib")
DEFAULT_EXPERIMENT = "geoir-intent-classification"
MIN_PER_CLASS = 5                 # fewer examples of a class give a meaningless test score for it


# --------------------------------------------------------------------------------------------- data
def load_dataset(path: Path, classes: tuple[str, ...] = INTENT_CLASSES) -> tuple[list[str], list[str]]:
    """Read and validate the training JSON; returns (queries, labels). Raises ValueError on invalid data."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: not valid JSON ({e})") from None
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path}: expected a non-empty JSON list of {{'query': ..., 'label': ...}} objects")

    errors, seen, queries, labels, duplicates = [], {}, [], [], 0
    for i, item in enumerate(data):
        if not isinstance(item, dict) or not isinstance(item.get("query"), str) or not isinstance(item.get("label"), str):
            errors.append(f"#{i}: expected {{'query': str, 'label': str}}, got {item!r}"[:200])
            continue
        query, label = " ".join(item["query"].split()), item["label"].strip()
        if not query:
            errors.append(f"#{i}: empty query")
            continue
        if label not in classes:
            errors.append(f"#{i}: unexpected label {label!r} (query {query!r}); expected one of {list(classes)}")
            continue
        key = query.casefold()
        if key in seen:
            if seen[key] != label:
                errors.append(f"#{i}: {query!r} is labelled both {seen[key]!r} and {label!r}")
            else:
                duplicates += 1
            continue
        seen[key] = label
        queries.append(query)
        labels.append(label)
    if errors:
        raise ValueError(f"{path}: {len(errors)} invalid entries:\n  " + "\n  ".join(errors[:20]))

    counts = Counter(labels)
    print(f"{path}: {len(data)} entries, {len(queries)} unique queries"
          + (f" ({duplicates} duplicates dropped)" if duplicates else ""))
    width = max(map(len, classes))
    for c in classes:
        print(f"  {c:<{width}}  {counts.get(c, 0):4d}")
    missing = [c for c in classes if counts.get(c, 0) == 0]
    if missing:
        raise ValueError(f"{path}: no examples of {missing}; every class of {list(classes)} is needed")
    small = [c for c in classes if counts[c] < MIN_PER_CLASS]
    if small:
        raise ValueError(f"{path}: fewer than {MIN_PER_CLASS} examples of {small}; the stratified split needs more")
    lo, hi = min(counts.values()), max(counts.values())
    if hi > 2 * lo:
        print(f"WARNING: imbalanced classes (largest {hi}, smallest {lo}); macro F1 is the fairer metric")
    return queries, labels


# --------------------------------------------------------------------------------------------- model
def make_classifier(name: str):
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    if name == "linear_svc":
        from sklearn.svm import LinearSVC
        return LinearSVC(random_state=RANDOM_STATE)
    raise ValueError(f"unknown classifier {name!r}")


def build_artifact(model, classifier: str, embedding_dim: int, extra: dict) -> dict:
    """The dict `IntentClassifier` loads: the linear layer as numpy arrays, rows in the order of `classes`."""
    coef = np.asarray(model.coef_, dtype=np.float32)
    intercept = np.asarray(model.intercept_, dtype=np.float32).reshape(-1)
    if coef.shape[0] != len(model.classes_):
        raise ValueError(f"expected one weight row per class, got coef {coef.shape} for {len(model.classes_)} classes")
    import sklearn
    return {
        "format": ARTIFACT_FORMAT,
        "classes": [str(c) for c in model.classes_],
        "coef": coef,
        "intercept": intercept,
        "embedding_model_name": MODEL_NAME,
        "use_query_prefix": USE_QUERY_PREFIX,
        "embedding_dim": embedding_dim,
        "classifier": classifier,
        "score_type": "probability" if classifier == "logreg" else "softmax_of_decision_function",
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **extra,
    }


def check_artifact(artifact: dict, model, x_test: np.ndarray) -> None:
    """The numpy inference of `IntentClassifier` must reproduce the sklearn model on the test embeddings."""
    clf = IntentClassifier.from_artifact(artifact)
    ours = [p.label for p in clf.predict_from_embeddings(x_test)]
    theirs = [str(c) for c in model.predict(x_test)]
    if ours != theirs:
        bad = sum(a != b for a, b in zip(ours, theirs))
        raise RuntimeError(f"artifact predictions differ from the sklearn model on {bad} test queries")
    if hasattr(model, "predict_proba"):
        if not np.allclose(clf.scores_from_embeddings(x_test), model.predict_proba(x_test), atol=1e-4):
            raise RuntimeError("artifact probabilities differ from LogisticRegression.predict_proba")


# --------------------------------------------------------------------------------------------- reports
def plot_confusion_matrix(cm: np.ndarray, classes: list[str], path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    threshold = cm.max() / 2 if cm.size and cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def format_confusion_matrix(cm: np.ndarray, classes: list[str]) -> str:
    width = max(max(map(len, classes)), 5)
    head = " " * (width + 2) + " ".join(f"{c[:width]:>{width}}" for c in classes)
    rows = [f"{c:<{width}}  " + " ".join(f"{v:>{width}d}" for v in row) for c, row in zip(classes, cm)]
    return "\n".join(["true \\ predicted", head, *rows])


# --------------------------------------------------------------------------------------------- main
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, type=Path, help='JSON list of {"query": ..., "label": ...}')
    p.add_argument("--train-ratio", type=float, default=0.8, help="share of the data used for training (default 0.8)")
    p.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_OUT, help=f"default {DEFAULT_MODEL_OUT}")
    p.add_argument("--experiment-name", default=DEFAULT_EXPERIMENT, help=f"MLflow experiment (default {DEFAULT_EXPERIMENT})")
    p.add_argument("--classifier", choices=["logreg", "linear_svc"], default="logreg")
    args = p.parse_args(argv)
    if not 0.0 < args.train_ratio < 1.0:
        p.error(f"--train-ratio must be between 0 and 1, got {args.train_ratio}")
    if not args.data.exists():
        p.error(f"--data {args.data}: file not found")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    try:
        import mlflow
    except ImportError:
        print("mlflow is not installed: run `uv sync` (it is in the 'train' dependency group)", file=sys.stderr)
        return 1
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    from sklearn.model_selection import train_test_split

    queries, labels = load_dataset(args.data)
    classes = list(INTENT_CLASSES)

    t0 = time.perf_counter()
    encoder = QueryEncoder(MODEL_NAME, use_prefix=USE_QUERY_PREFIX)
    x = encoder.encode_semantic_batch(queries, show_progress_bar=True)
    y = np.array(labels)
    print(f"embedded {len(queries)} queries with {MODEL_NAME} (use_query_prefix={USE_QUERY_PREFIX}): "
          f"{x.shape} in {time.perf_counter() - t0:.1f}s")

    idx = np.arange(len(queries))
    try:
        idx_train, idx_test = train_test_split(idx, train_size=args.train_ratio, stratify=y,
                                               random_state=RANDOM_STATE)
    except ValueError as e:
        print(f"cannot split with --train-ratio {args.train_ratio}: {e}", file=sys.stderr)
        return 1
    x_train, x_test, y_train, y_test = x[idx_train], x[idx_test], y[idx_train], y[idx_test]

    model = make_classifier(args.classifier)
    t0 = time.perf_counter()
    model.fit(x_train, y_train)
    print(f"trained {type(model).__name__} on {len(idx_train)} queries in {time.perf_counter() - t0:.2f}s, "
          f"testing on {len(idx_test)}")

    y_pred = model.predict(x_test)
    acc = accuracy_score(y_test, y_pred)
    macro = f1_score(y_test, y_pred, labels=classes, average="macro", zero_division=0)
    weighted = f1_score(y_test, y_pred, labels=classes, average="weighted", zero_division=0)
    per_class = f1_score(y_test, y_pred, labels=classes, average=None, zero_division=0)
    report = classification_report(y_test, y_pred, labels=classes, digits=3, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    cm_text = format_confusion_matrix(cm, classes)

    print(f"\naccuracy     {acc:.4f}\nmacro F1     {macro:.4f}\nweighted F1  {weighted:.4f}\n")
    print(report)
    print("confusion matrix (rows: true, columns: predicted)\n" + cm_text)

    artifact = build_artifact(model, args.classifier, int(x.shape[1]), {
        "data_path": str(args.data), "num_train": int(len(idx_train)), "num_test": int(len(idx_test)),
        "random_state": RANDOM_STATE,
        "test_metrics": {"accuracy": float(acc), "macro_f1": float(macro), "weighted_f1": float(weighted)},
    })
    check_artifact(artifact, model, x_test)
    import joblib
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.model_out)
    print(f"\nsaved {args.model_out} ({args.model_out.stat().st_size / 1024:.0f} KiB)")

    errors = [(queries[i], t, p) for i, t, p in zip(idx_test, y_test, y_pred) if t != p]
    mlflow.set_experiment(args.experiment_name)
    with mlflow.start_run(run_name=f"{args.classifier}-{args.data.stem}") as run:
        mlflow.log_params({
            "data_path": str(args.data), "train_ratio": args.train_ratio, "num_samples": len(queries),
            "num_train": len(idx_train), "num_test": len(idx_test), "classifier": args.classifier,
            "embedding_model_name": MODEL_NAME, "use_query_prefix": USE_QUERY_PREFIX,
            "embedding_dim": int(x.shape[1]), "random_state": RANDOM_STATE,
        })
        mlflow.log_metrics({"accuracy": acc, "macro_f1": macro, "weighted_f1": weighted,
                            **{f"f1_{c}": float(f) for c, f in zip(classes, per_class)}})
        mlflow.set_tags({"python": platform.python_version(), "sklearn": artifact["sklearn_version"]})
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "classification_report.txt").write_text(
                f"{report}\nconfusion matrix (rows: true, columns: predicted)\n{cm_text}\n", encoding="utf-8")
            plot_confusion_matrix(cm, classes, tmp / "confusion_matrix.png",
                                  f"{args.classifier} · accuracy {acc:.3f} · macro F1 {macro:.3f}")
            (tmp / "misclassified.tsv").write_text(
                "query\ttrue\tpredicted\n" + "".join(f"{q}\t{t}\t{p}\n" for q, t, p in errors), encoding="utf-8")
            for name in ("classification_report.txt", "confusion_matrix.png", "misclassified.tsv"):
                mlflow.log_artifact(str(tmp / name))
        mlflow.log_artifact(str(args.model_out))
        print(f"MLflow run {run.info.run_id} in experiment {args.experiment_name!r} ({mlflow.get_tracking_uri()})")
    if errors:
        print(f"\n{len(errors)} misclassified test queries:")
        for q, t, p in errors:
            print(f"  {t:>17} -> {p:<17} {q}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
