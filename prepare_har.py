"""Load the nine HAR curves and create a reproducible subject-held-out split."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

CHANNELS = [f"{sensor}_{axis}" for sensor in ("body_acc", "body_gyro", "total_acc")
            for axis in "xyz"]
SEED = 54


def prepare(data_dir=Path("data/UCI HAR Dataset"), output=Path("results/har")):
    output.mkdir(parents=True, exist_ok=True)
    labels = dict(line.split(maxsplit=1) for line in
                  (data_dir / "activity_labels.txt").read_text().splitlines())
    wanted = {int(i): name for i, name in labels.items()
              if name in ("WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS")}
    assert len(wanted) == 2
    arrays, frames, hashes = {}, [], {}
    for part in ("train", "test"):
        def read(relative, dtype=float):
            path = data_dir / relative
            hashes[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
            return np.loadtxt(path, dtype=dtype)
        y_raw = read(Path(part) / f"y_{part}.txt", int)
        subjects = read(Path(part) / f"subject_{part}.txt", int)
        keep = np.isin(y_raw, list(wanted))
        curves = np.stack([read(Path(part) / "Inertial Signals" / f"{ch}_{part}.txt")
                           for ch in CHANNELS], axis=1)
        assert curves.shape == (len(y_raw), 9, 128)
        assert len(subjects) == len(y_raw)
        curves, subjects, y_raw = curves[keep], subjects[keep], y_raw[keep]
        y = np.array([int(wanted[i] == "WALKING_UPSTAIRS") for i in y_raw])
        assert np.isfinite(curves).all(), "Missing or infinite signal values"
        arrays[f"X_{part}"] = curves
        arrays[f"y_{part}"] = y
        arrays[f"subject_{part}"] = subjects
        frames.append(pd.DataFrame({"official_split": part,
                                    "original_row_1based": np.flatnonzero(keep) + 1,
                                    "subject": subjects, "activity_id": y_raw,
                                    "label": y, "split": part}))
    train, test = frames
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
                  .split(arrays["X_train"], arrays["y_train"], arrays["subject_train"]))
    train.loc[tr, "split"] = "training"
    train.loc[va, "split"] = "validation"
    test["split"] = "test"
    arrays.update(training_indices=tr, validation_indices=va)
    groups = [set(train.loc[tr, "subject"]), set(train.loc[va, "subject"]), set(test.subject)]
    assert all(not groups[i] & groups[j] for i in range(3) for j in range(i))
    manifest = pd.concat(frames, ignore_index=True)
    summary = {}
    for split, frame in manifest.groupby("split", sort=False):
        summary[split] = {"samples": len(frame), "upstairs": int(frame.label.sum()),
                          "downstairs": int((frame.label == 0).sum()),
                          "subjects": sorted(frame.subject.unique().tolist()),
                          "subject_count": int(frame.subject.nunique()),
                          "missing_values": 0, "infinite_values": 0}
    summary.update(seed=SEED, channels=CHANNELS, shape="samples x 9 x 128",
                   label_mapping={"1": "WALKING_UPSTAIRS", "0": "WALKING_DOWNSTAIRS"},
                   fsfc_labels="2 * label - 1", source_sha256=hashes)
    manifest.to_csv(output / "split_manifest.csv", index=False)
    (output / "data_summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(output / "prepared.npz", **arrays)
    print(json.dumps({key: summary[key] for key in ("training", "validation", "test")}, indent=2))
    return arrays


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/UCI HAR Dataset"))
    parser.add_argument("--output", type=Path, default=Path("results/har"))
    args = parser.parse_args()
    prepare(args.data_dir, args.output)
