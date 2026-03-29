"""
Task 1: Skip Prediction — Stacked ensemble using ALL training data.
Artist-level features, user-artist affinity, temporal signals.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from feature_engineering import (
    build_session_features,
    add_user_features_to_sessions,
    _fast_parse,
)


def get_feature_cols(df):
    exclude = {"session_id", "user_id", "timestamp"}
    return [c for c in df.columns if c not in exclude and df[c].dtype in [np.float64, np.int64, float, int]]


def _make_base_models(fast: bool = False):
    n_est = 300 if fast else 1000
    depth = 6 if fast else 7
    rf_n = 200 if fast else 500
    et_n = 200 if fast else 500
    gb_n = 200 if fast else 500
    models = [
        ("xgb", XGBClassifier(
            n_estimators=n_est, max_depth=depth, learning_rate=0.08 if fast else 0.05,
            subsample=0.85, colsample_bytree=0.75, min_child_weight=3,
            reg_alpha=0.1, reg_lambda=1.0, gamma=0.05,
            eval_metric="logloss", random_state=42, verbosity=0,
            n_jobs=-1, tree_method="hist",
        )),
        ("lgbm", LGBMClassifier(
            n_estimators=n_est, max_depth=depth, learning_rate=0.08 if fast else 0.05,
            subsample=0.85, colsample_bytree=0.75, min_child_weight=3,
            reg_alpha=0.1, reg_lambda=1.0,
            random_state=42, verbose=-1, n_jobs=-1,
        )),
        ("rf", RandomForestClassifier(
            n_estimators=rf_n, max_depth=18 if fast else 20, min_samples_leaf=3,
            max_features="sqrt", random_state=42, n_jobs=-1,
        )),
    ]
    if not fast:
        models += [
            ("et", ExtraTreesClassifier(
                n_estimators=et_n, max_depth=20, min_samples_leaf=3,
                max_features="sqrt", random_state=42, n_jobs=-1,
            )),
            ("gb", GradientBoostingClassifier(
                n_estimators=gb_n, max_depth=5, learning_rate=0.05,
                subsample=0.8, max_features="sqrt", random_state=42,
            )),
        ]
    return models


def train_and_predict_task1(
    sessions_train, sessions_holdout, tracks,
    all_users, user_session_stats=None,
    artist_stats=None, user_artist_plays=None, user_artist_skips=None,
    fast: bool = False,
    max_train_samples: int | None = None,
):
    """
    If fast=True: 3 base models, 3-fold CV, fewer trees, optional stratified subsample.
    """
    if max_train_samples is not None and len(sessions_train) > max_train_samples:
        from sklearn.model_selection import train_test_split
        y_arr = sessions_train["skip_labels"].map(lambda x: _fast_parse(x)[-1]).values.astype(int)
        idx_all = np.arange(len(sessions_train))
        idx_train, _ = train_test_split(
            idx_all, train_size=max_train_samples, stratify=y_arr, random_state=42,
        )
        sessions_train = sessions_train.iloc[idx_train].reset_index(drop=True)
        print(f"[Task 1] Stratified subsample: {len(sessions_train)} sessions (max {max_train_samples})")

    print(f"[Task 1] Building training features ({len(sessions_train)} sessions)...")
    train_feats, train_labels = build_session_features(
        sessions_train, tracks, is_holdout=False,
        artist_stats=artist_stats,
        user_artist_plays=user_artist_plays,
        user_artist_skips=user_artist_skips,
    )
    train_feats = add_user_features_to_sessions(
        train_feats, sessions_train, all_users, user_session_stats,
    )

    print("[Task 1] Building holdout features...")
    holdout_feats, _ = build_session_features(
        sessions_holdout, tracks, is_holdout=True,
        artist_stats=artist_stats,
        user_artist_plays=user_artist_plays,
        user_artist_skips=user_artist_skips,
    )
    holdout_feats = add_user_features_to_sessions(
        holdout_feats, sessions_holdout, all_users, user_session_stats,
    )

    feature_cols = get_feature_cols(train_feats)
    feature_cols = [c for c in feature_cols if c in holdout_feats.columns]

    X_train = train_feats[feature_cols].fillna(0).values
    y_train = np.array(train_labels, dtype=int)
    X_holdout = holdout_feats[feature_cols].fillna(0).values

    print(f"[Task 1] Training set: {X_train.shape}, Holdout: {X_holdout.shape}")
    print(f"[Task 1] Features: {len(feature_cols)}")
    print(f"[Task 1] Train skip rate: {y_train.mean():.3f}")

    # ── Stacked Generalization ───────────────────────────────────────────
    n_splits = 3 if fast else 5
    base_list = _make_base_models(fast=fast)
    n_models = len(base_list)
    print(f"[Task 1] Stacked generalization ({n_splits}-fold, {n_models} models)...")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    oof_probas = np.zeros((len(X_train), n_models))
    test_probas = np.zeros((len(X_holdout), n_models))
    cv_scores = []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        fold_models = _make_base_models(fast=fast)
        fold_test = np.zeros((len(X_holdout), n_models))

        for j, (name, model) in enumerate(fold_models):
            model.fit(X_train[tr_idx], y_train[tr_idx])
            oof_probas[val_idx, j] = model.predict_proba(X_train[val_idx])[:, 1]
            fold_test[:, j] = model.predict_proba(X_holdout)[:, 1]

        test_probas += fold_test / n_splits

        fold_preds = (oof_probas[val_idx, 0] >= 0.5).astype(int)
        acc = accuracy_score(y_train[val_idx], fold_preds)
        cv_scores.append(acc)
        print(f"  Fold {fold+1}: XGB accuracy = {acc:.4f}")

    mean_cv = np.mean(cv_scores)
    print(f"[Task 1] Mean CV accuracy (XGB only): {mean_cv:.4f}")

    # Meta-learner
    meta = LogisticRegression(C=1.0, random_state=42, max_iter=1000)
    meta.fit(oof_probas, y_train)

    meta_oof_acc = accuracy_score(y_train, meta.predict(oof_probas))
    print(f"[Task 1] Stacked OOF accuracy: {meta_oof_acc:.4f}")

    ensemble_proba = meta.predict_proba(test_probas)[:, 1]
    predictions = (ensemble_proba >= 0.5).astype(int)

    print(f"[Task 1] Predicted {predictions.sum()} skips out of {len(predictions)}")

    # Feature importance
    final_xgb = _make_base_models(fast=fast)[0][1]
    final_xgb.fit(X_train, y_train)
    importances = final_xgb.feature_importances_
    top_feats = sorted(zip(feature_cols, importances), key=lambda x: -x[1])[:10]
    print("[Task 1] Top 10 features:")
    for name, imp in top_feats:
        print(f"  {name}: {imp:.4f}")

    return predictions, meta_oof_acc, feature_cols, importances
