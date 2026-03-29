"""
Task 2: Promotion Allocation — Stacked ensemble with all cross-task data.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from feature_engineering import build_user_features, get_user_feature_columns

N_PROMOTIONS = 125


def _make_base_models(fast: bool = False):
    n_est = 300 if fast else 800
    rf_n = 200 if fast else 500
    models = [
        ("xgb", XGBRegressor(
            n_estimators=n_est, max_depth=5, learning_rate=0.08 if fast else 0.05,
            subsample=0.85, colsample_bytree=0.75, min_child_weight=3,
            reg_alpha=0.1, reg_lambda=1.0, gamma=0.05,
            random_state=42, verbosity=0, n_jobs=-1, tree_method="hist",
        )),
        ("lgbm", LGBMRegressor(
            n_estimators=n_est, max_depth=5, learning_rate=0.08 if fast else 0.05,
            subsample=0.85, colsample_bytree=0.75, min_child_weight=3,
            reg_alpha=0.1, reg_lambda=1.0,
            random_state=42, verbose=-1, n_jobs=-1,
        )),
        ("rf", RandomForestRegressor(
            n_estimators=rf_n, max_depth=18 if fast else 20, min_samples_leaf=3,
            max_features="sqrt", random_state=42, n_jobs=-1,
        )),
    ]
    if not fast:
        models += [
            ("et", ExtraTreesRegressor(
                n_estimators=500, max_depth=20, min_samples_leaf=3,
                max_features="sqrt", random_state=42, n_jobs=-1,
            )),
            ("gb", GradientBoostingRegressor(
                n_estimators=500, max_depth=5, learning_rate=0.05,
                subsample=0.8, max_features="sqrt", random_state=42,
            )),
        ]
    return models


def train_and_predict_task2(users_train, users_holdout, tracks, user_session_stats=None, fast: bool = False):
    has_stats = user_session_stats is not None
    print(f"[Task 2] Building user features (session stats: {has_stats}, fast: {fast})...")

    train_feat = build_user_features(users_train, tracks, user_session_stats)
    holdout_feat = build_user_features(users_holdout, tracks, user_session_stats)

    feature_cols = get_user_feature_columns(include_session_stats=has_stats)
    feature_cols = [c for c in feature_cols if c in train_feat.columns and c in holdout_feat.columns]

    X_train = train_feat[feature_cols].fillna(0).values
    y_train = users_train["future_clv"].values
    X_holdout = holdout_feat[feature_cols].fillna(0).values

    print(f"[Task 2] Training set: {X_train.shape}, Holdout: {X_holdout.shape}")
    print(f"[Task 2] Features: {len(feature_cols)}")

    n_splits = 3 if fast else 5
    base_list = _make_base_models(fast=fast)
    n_models = len(base_list)
    print(f"[Task 2] Stacked generalization ({n_splits}-fold, {n_models} models)...")
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    oof = np.zeros((len(X_train), n_models))
    test_preds = np.zeros((len(X_holdout), n_models))
    cv_maes, cv_r2s = [], []

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_train)):
        fold_models = _make_base_models(fast=fast)
        fold_test = np.zeros((len(X_holdout), n_models))

        for j, (name, model) in enumerate(fold_models):
            model.fit(X_train[tr_idx], y_train[tr_idx])
            oof[val_idx, j] = model.predict(X_train[val_idx])
            fold_test[:, j] = model.predict(X_holdout)

        test_preds += fold_test / n_splits
        mae = mean_absolute_error(y_train[val_idx], oof[val_idx, 0])
        r2 = r2_score(y_train[val_idx], oof[val_idx, 0])
        cv_maes.append(mae)
        cv_r2s.append(r2)
        print(f"  Fold {fold+1}: XGB MAE = {mae:.2f}, R² = {r2:.4f}")

    meta = Ridge(alpha=1.0)
    meta.fit(oof, y_train)
    meta_preds = meta.predict(oof)
    meta_mae = mean_absolute_error(y_train, meta_preds)
    meta_r2 = r2_score(y_train, meta_preds)
    print(f"[Task 2] Stacked OOF MAE: {meta_mae:.2f}, R²: {meta_r2:.4f}")

    ensemble_pred = meta.predict(test_preds)
    holdout_clv = holdout_feat[["user_id"]].copy()
    holdout_clv["predicted_clv"] = ensemble_pred

    top = holdout_clv.nlargest(N_PROMOTIONS, "predicted_clv")
    selected_ids = set(top["user_id"].values)

    print(f"[Task 2] Selected {len(selected_ids)} users, mean CLV: {top['predicted_clv'].mean():.2f}")

    final_xgb = _make_base_models(fast=fast)[0][1]
    final_xgb.fit(X_train, y_train)
    importances = final_xgb.feature_importances_
    top_feats = sorted(zip(feature_cols, importances), key=lambda x: -x[1])[:10]
    print("[Task 2] Top 10 features:")
    for name, imp in top_feats:
        print(f"  {name}: {imp:.4f}")

    return selected_ids, meta_mae, meta_r2, feature_cols, importances, holdout_clv
