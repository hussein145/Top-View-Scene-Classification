import pandas as pd


def _load(file):
    df = pd.read_csv(file)
    df.columns = [c.strip().lower() for c in df.columns]
    if "image_id" not in df.columns:
        raise ValueError("CSV must have an 'image_id' column")

    # label column can be called "label" or "prediction", else take the other column
    label_col = next((c for c in ("label", "prediction") if c in df.columns), None)
    if label_col is None:
        others = [c for c in df.columns if c != "image_id"]
        if not others:
            raise ValueError("CSV needs a label/prediction column")
        label_col = others[0]

    df = df[["image_id", label_col]].rename(columns={label_col: "label"})
    df["image_id"] = df["image_id"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    return df


def compare(file_a, file_b):
    """file_a = reference, file_b = predictions to check."""
    a, b = _load(file_a), _load(file_b)
    merged = a.merge(b, on="image_id", suffixes=("_ref", "_pred"))

    if merged.empty:
        raise ValueError("No matching image_id between the two files")

    merged["match"] = merged["label_ref"] == merged["label_pred"]
    correct = int(merged["match"].sum())
    total = len(merged)

    per_class = (
        merged.groupby("label_ref")["match"].agg(["mean", "sum", "count"])
        .rename(columns={"mean": "accuracy", "sum": "correct", "count": "total"})
        .sort_values("accuracy")
    )

    return {
        "accuracy": correct / total,
        "correct": correct,
        "total": total,
        "only_in_a": len(set(a["image_id"]) - set(b["image_id"])),
        "only_in_b": len(set(b["image_id"]) - set(a["image_id"])),
        "per_class": per_class,
        "mismatches": merged[~merged["match"]].drop(columns="match").reset_index(drop=True),
    }