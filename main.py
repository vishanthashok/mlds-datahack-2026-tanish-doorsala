"""
Lyra DataHack 2026 — Main Pipeline

Default: FAST mode (minutes). Use --full for slower, heavier training.

Usage:
    python main.py              # fast (default)
    python main.py --full       # all training sessions, 5 models, user-artist stats
    MLDS_FAST=0 python main.py  # same as --full
"""

import sys
import os
import time
import json
import argparse

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from feature_engineering import (
    build_user_session_stats,
    build_artist_skip_rates,
    build_user_artist_history,
    build_combined_user_table,
)
from task1_model import train_and_predict_task1
from task2_model import train_and_predict_task2

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SUBMISSION_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "submission")
ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")


def main():
    parser = argparse.ArgumentParser(description="Lyra DataHack pipeline")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Full run: all sessions, 5 base models, 5-fold CV, user-artist history (slow)",
    )
    args = parser.parse_args()
    full = args.full or os.environ.get("MLDS_FAST", "1").lower() in ("0", "false", "no", "full")

    fast = not full
    t0 = time.time()
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    print("=" * 70)
    print("Loading data...")
    print(f"  Mode: {'FAST' if fast else 'FULL (slow)'}")
    print("=" * 70)

    tracks = pd.read_csv(os.path.join(DATA_DIR, "tracks.csv"))
    sessions_train = pd.read_csv(os.path.join(DATA_DIR, "streaming_sessions_train.csv"))
    sessions_holdout = pd.read_csv(os.path.join(DATA_DIR, "streaming_sessions_holdout.csv"))
    users_train = pd.read_csv(os.path.join(DATA_DIR, "users_train.csv"))
    users_holdout = pd.read_csv(os.path.join(DATA_DIR, "users_holdout.csv"))

    print(f"  Tracks: {tracks.shape}")
    print(f"  Sessions train: {sessions_train.shape}")
    print(f"  Sessions holdout: {sessions_holdout.shape}")
    print(f"  Users train: {users_train.shape}")
    print(f"  Users holdout: {users_holdout.shape}")
    print()

    all_users = build_combined_user_table(users_train, users_holdout)
    print(f"Combined user table: {len(all_users)} users")

    print("Computing user session statistics...")
    t1 = time.time()
    user_session_stats = build_user_session_stats(sessions_train)
    print(f"  Done: {time.time() - t1:.1f}s")

    print("Computing artist skip rates...")
    t1 = time.time()
    artist_stats = build_artist_skip_rates(tracks)
    print(f"  Done: {time.time() - t1:.1f}s, {len(artist_stats)} artists")

    user_artist_plays, user_artist_skips = None, None
    if not fast:
        print("Computing user-artist history (slow)...")
        t1 = time.time()
        user_artist_plays, user_artist_skips = build_user_artist_history(sessions_train, tracks)
        print(f"  Done: {time.time() - t1:.1f}s, {len(user_artist_plays)} pairs")
    else:
        print("Skipping user-artist history (fast mode — use --full to enable)")
    print()

    max_samples = 100_000 if fast else None

    print("=" * 70)
    print("TASK 1: Skip Prediction")
    print("=" * 70)

    skip_preds, cv_acc, t1_fcols, t1_imp = train_and_predict_task1(
        sessions_train, sessions_holdout, tracks,
        all_users, user_session_stats,
        artist_stats, user_artist_plays, user_artist_skips,
        fast=fast,
        max_train_samples=max_samples,
    )

    sess_sub = pd.read_csv(os.path.join(SUBMISSION_DIR, "streaming_sessions_submission.csv"))
    sess_sub["predicted_skip_label(0/1)"] = skip_preds
    sess_sub.to_csv(os.path.join(SUBMISSION_DIR, "streaming_sessions_submission.csv"), index=False)
    print(f"\n[Task 1] Submission written. CV accuracy: {cv_acc:.4f}")
    print()

    print("=" * 70)
    print("TASK 2: Promotion Allocation")
    print("=" * 70)

    sel_ids, cv_mae, cv_r2, t2_fcols, t2_imp, holdout_clv = train_and_predict_task2(
        users_train, users_holdout, tracks, user_session_stats,
        fast=fast,
    )

    user_sub = pd.read_csv(os.path.join(SUBMISSION_DIR, "users_submission.csv"))
    user_sub["selected(0/1)"] = user_sub["user_id"].apply(lambda uid: 1 if uid in sel_ids else 0)
    user_sub.to_csv(os.path.join(SUBMISSION_DIR, "users_submission.csv"), index=False)
    print(f"\n[Task 2] Submission written. Selected {user_sub['selected(0/1)'].sum()} users.")
    print()

    artifacts = {
        "mode": "fast" if fast else "full",
        "task1_cv_accuracy": float(cv_acc),
        "task1_n_skips": int(skip_preds.sum()),
        "task1_n_total": int(len(skip_preds)),
        "task1_features": {n: float(v) for n, v in zip(t1_fcols, t1_imp)},
        "task2_cv_mae": float(cv_mae),
        "task2_cv_r2": float(cv_r2),
        "task2_n_selected": int(user_sub["selected(0/1)"].sum()),
        "task2_features": {n: float(v) for n, v in zip(t2_fcols, t2_imp)},
        "elapsed_seconds": time.time() - t0,
    }
    with open(os.path.join(ARTIFACTS_DIR, "results.json"), "w") as f:
        json.dump(artifacts, f, indent=2)
    holdout_clv.to_csv(os.path.join(ARTIFACTS_DIR, "holdout_clv_predictions.csv"), index=False)

    elapsed = time.time() - t0
    print("=" * 70)
    print(f"Pipeline complete in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"  Task 1 stacked CV accuracy: {cv_acc:.4f}")
    print(f"  Task 2 stacked CV MAE: {cv_mae:.2f} | R²: {cv_r2:.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
