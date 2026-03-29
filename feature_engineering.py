"""
Feature engineering for Lyra DataHack 2026.
Optimized for speed: json.loads, minimal inner-loop work, precomputed lookups.
Cross-task data usage: all user tables and session data feed both tasks.
"""

import json
import numpy as np
import pandas as pd

AUDIO_FEATURES = [
    "valence", "acousticness", "danceability", "energy", "explicit",
    "instrumentalness", "key", "liveness", "loudness", "mode",
    "popularity", "speechiness", "tempo", "year",
]

CONTRAST_FEATURES = ["valence", "energy", "danceability", "tempo", "loudness", "popularity"]


def _fast_parse(val):
    """Fast list parsing using json.loads, 8x faster than ast.literal_eval."""
    if isinstance(val, list):
        return val
    return json.loads(str(val).replace("null", "0").replace("None", "0"))


def _fast_parse_holdout(val):
    """Parse holdout skip labels — last value is null, replace with -1 sentinel."""
    if isinstance(val, list):
        return val
    return json.loads(str(val).replace("null", "-1").replace("None", "-1"))


# ═══════════════════════════════════════════════════════════════════════════════
# Pre-computation: stats from ALL training data
# ═══════════════════════════════════════════════════════════════════════════════

def build_user_session_stats(sessions_df):
    """Per-user session aggregates — vectorized parsing (much faster than row iloc)."""
    skips_series = sessions_df["skip_labels"].map(_fast_parse)
    n_list = skips_series.map(len)
    ns_list = skips_series.map(sum)
    skip_rates = ns_list / n_list.clip(lower=1)
    last_song = skips_series.map(lambda s: s[-1] if len(s) else 0)
    agg = pd.DataFrame({
        "user_id": sessions_df["user_id"].values,
        "sess_len": n_list.values,
        "sess_skips": ns_list.values,
        "sess_skip_rate": skip_rates.values,
        "last_song_skip": last_song.values,
    })

    stats = agg.groupby("user_id").agg(
        user_n_sessions=("sess_len", "count"),
        user_avg_sess_len=("sess_len", "mean"),
        user_median_sess_len=("sess_len", "median"),
        user_max_sess_len=("sess_len", "max"),
        user_avg_sess_skip_rate=("sess_skip_rate", "mean"),
        user_std_sess_skip_rate=("sess_skip_rate", "std"),
        user_min_sess_skip_rate=("sess_skip_rate", "min"),
        user_max_sess_skip_rate=("sess_skip_rate", "max"),
        user_total_skips=("sess_skips", "sum"),
        user_total_tracks=("sess_len", "sum"),
        user_last_song_skip_rate=("last_song_skip", "mean"),
    ).reset_index()
    stats["user_std_sess_skip_rate"] = stats["user_std_sess_skip_rate"].fillna(0)
    stats["user_skip_rate_range"] = stats["user_max_sess_skip_rate"] - stats["user_min_sess_skip_rate"]
    stats["user_skip_per_session"] = stats["user_total_skips"] / stats["user_n_sessions"].clip(lower=1)
    return stats


def build_artist_skip_rates(tracks_df):
    """Per-artist average skip rate — powerful signal for skip prediction."""
    valid = tracks_df[tracks_df["avg_skip_pct"].notna()]
    artist_stats = valid.groupby("artist_name").agg(
        artist_avg_skip=("avg_skip_pct", "mean"),
        artist_track_count=("track_id", "count"),
        artist_avg_pop=("popularity", "mean"),
    ).reset_index()
    return artist_stats


def build_user_artist_history(sessions_df, tracks_df):
    """Per-user-artist skip history: has this user heard this artist before?"""
    track_to_artist = tracks_df.set_index("track_id")["artist_name"].to_dict()

    user_artist_plays = {}
    user_artist_skips = {}

    for i in range(len(sessions_df)):
        uid = sessions_df.iloc[i]["user_id"]
        tids = _fast_parse(sessions_df.iloc[i]["track_ids"])
        skips = _fast_parse(sessions_df.iloc[i]["skip_labels"])

        for tid, skip in zip(tids, skips):
            artist = track_to_artist.get(tid)
            if artist is None:
                continue
            key = (uid, artist)
            user_artist_plays[key] = user_artist_plays.get(key, 0) + 1
            user_artist_skips[key] = user_artist_skips.get(key, 0) + skip

    return user_artist_plays, user_artist_skips


def build_combined_user_table(users_train, users_holdout):
    all_users = pd.concat([users_train, users_holdout], ignore_index=True)
    return all_users.drop_duplicates(subset="user_id", keep="first")


# ═══════════════════════════════════════════════════════════════════════════════
# Task 1 Features — optimized for ALL training data
# ═══════════════════════════════════════════════════════════════════════════════

def build_session_features(sessions_df, tracks_df, is_holdout=False,
                           artist_stats=None, user_artist_plays=None,
                           user_artist_skips=None):
    """
    Build per-session features. Optimized loop: json parsing, precomputed dicts,
    minimal inner-loop work.
    """
    tracks_idx = tracks_df.set_index("track_id")
    track_skip = tracks_idx["avg_skip_pct"].to_dict()
    track_plays = tracks_idx["play_count"].to_dict()
    track_artist = tracks_idx["artist_name"].to_dict()

    # Precompute compact audio arrays per track for fast context averaging
    audio_dicts = {af: tracks_idx[af].to_dict() for af in AUDIO_FEATURES}

    artist_skip_map = {}
    artist_pop_map = {}
    if artist_stats is not None:
        artist_skip_map = artist_stats.set_index("artist_name")["artist_avg_skip"].to_dict()
        artist_pop_map = artist_stats.set_index("artist_name")["artist_avg_pop"].to_dict()

    n = len(sessions_df)
    cols = {}

    # Pre-allocate all feature arrays
    scalar_feats = [
        "session_length", "log_session_length",
        "skip_rate_session", "n_skips_session", "n_known",
        "skip_rate_last_2", "skip_rate_last_3", "skip_rate_last_5",
        "skip_rate_last_7", "skip_rate_last_10", "skip_rate_last_20",
        "skip_streak_end", "play_streak_end",
        "last_skip", "second_last_skip", "third_last_skip",
        "skip_acceleration", "skip_variance", "skip_entropy",
        "weighted_skip_rate",
        "last_track_skip_rate", "last_track_play_count",
        "log_last_track_plays", "last_track_is_rare",
        "last_artist_skip_rate", "last_artist_pop",
        "user_artist_familiarity", "user_artist_skip_rate",
        "ctx_avg_skip_rate", "ctx_skip_rate_std",
        "skip_rate_contrast",
        "n_unique_tracks", "repeat_ratio",
        "position_in_session", "position_ratio",
        "skip_rate_x_track_skip", "momentum_x_track_skip",
        "hour_of_day", "is_weekend",
    ]
    for af in AUDIO_FEATURES:
        scalar_feats.append(f"last_{af}")
    for af in AUDIO_FEATURES:
        scalar_feats.append(f"ctx_avg_{af}")
    for af in CONTRAST_FEATURES:
        scalar_feats.append(f"contrast_{af}")

    for name in scalar_feats:
        cols[name] = np.zeros(n, dtype=np.float64)

    session_ids = np.zeros(n, dtype=np.int64)
    labels = [] if not is_holdout else None

    # Column arrays for fast access
    tids_col = sessions_df["track_ids"].values
    skips_col = sessions_df["skip_labels"].values
    sid_col = sessions_df["session_id"].values
    slen_col = sessions_df["session_length"].values
    uid_col = sessions_df["user_id"].values
    ts_col = sessions_df["timestamp"].values if "timestamp" in sessions_df.columns else None

    for i in range(n):
        tids = _fast_parse(tids_col[i])

        if is_holdout:
            raw_skips = _fast_parse_holdout(skips_col[i])
            known = [s for s in raw_skips if s != -1]
        else:
            raw_skips = _fast_parse(skips_col[i])
            known = raw_skips[:-1]
            labels.append(raw_skips[-1])

        last_track = tids[-1]
        session_ids[i] = sid_col[i]
        sl = slen_col[i]
        uid = uid_col[i]

        nk = len(known)
        ns = sum(known) if nk > 0 else 0

        cols["session_length"][i] = sl
        cols["log_session_length"][i] = np.log1p(sl)
        cols["n_known"][i] = nk
        cols["n_skips_session"][i] = ns
        cols["skip_rate_session"][i] = ns / nk if nk > 0 else 0.0

        # Recent skip windows
        for w in [2, 3, 5, 7, 10, 20]:
            recent = known[-w:] if nk >= w else known
            cols[f"skip_rate_last_{w}"][i] = sum(recent) / len(recent) if recent else 0.0

        # Exponentially weighted skip rate
        if nk > 0:
            weights = np.exp(np.linspace(-2, 0, nk))
            cols["weighted_skip_rate"][i] = np.average(known, weights=weights)

        # Streak features
        if nk > 0:
            streak = 0
            for s in reversed(known):
                if s == 1:
                    streak += 1
                else:
                    break
            cols["skip_streak_end"][i] = streak
            ps = 0
            for s in reversed(known):
                if s == 0:
                    ps += 1
                else:
                    break
            cols["play_streak_end"][i] = ps
            cols["last_skip"][i] = known[-1]
            cols["second_last_skip"][i] = known[-2] if nk > 1 else 0
            cols["third_last_skip"][i] = known[-3] if nk > 2 else 0
            cols["skip_variance"][i] = np.var(known)

            p = ns / nk
            if 0 < p < 1:
                cols["skip_entropy"][i] = -p * np.log2(p) - (1 - p) * np.log2(1 - p)

        # Skip acceleration
        if nk >= 4:
            mid = nk // 2
            cols["skip_acceleration"][i] = sum(known[mid:]) / (nk - mid) - sum(known[:mid]) / mid

        # Track diversity
        unique_set = set(tids)
        cols["n_unique_tracks"][i] = len(unique_set)
        cols["repeat_ratio"][i] = 1.0 - len(unique_set) / len(tids) if tids else 0

        # Last track features
        last_sr = track_skip.get(last_track, 0.5)
        last_pc = track_plays.get(last_track, 0)
        cols["last_track_skip_rate"][i] = last_sr
        cols["last_track_play_count"][i] = last_pc
        cols["log_last_track_plays"][i] = np.log1p(last_pc)
        cols["last_track_is_rare"][i] = 1.0 if last_pc < 5 else 0.0

        # Last track audio
        for af in AUDIO_FEATURES:
            cols[f"last_{af}"][i] = audio_dicts[af].get(last_track, 0.0)

        # Artist features
        last_artist = track_artist.get(last_track, "")
        cols["last_artist_skip_rate"][i] = artist_skip_map.get(last_artist, 0.5)
        cols["last_artist_pop"][i] = artist_pop_map.get(last_artist, 50)

        # User-artist familiarity
        if user_artist_plays is not None:
            ua_key = (uid, last_artist)
            ua_plays = user_artist_plays.get(ua_key, 0)
            ua_skips = user_artist_skips.get(ua_key, 0)
            cols["user_artist_familiarity"][i] = np.log1p(ua_plays)
            cols["user_artist_skip_rate"][i] = ua_skips / ua_plays if ua_plays > 0 else 0.5

        # Context track aggregates (last 50 for speed)
        ctx = tids[:-1]
        if len(ctx) > 50:
            ctx = ctx[-50:]

        ctx_sr = [track_skip.get(t, 0.5) for t in ctx]
        ctx_mean = np.mean(ctx_sr) if ctx_sr else 0.5
        cols["ctx_avg_skip_rate"][i] = ctx_mean
        cols["ctx_skip_rate_std"][i] = np.std(ctx_sr) if len(ctx_sr) > 1 else 0.0
        cols["skip_rate_contrast"][i] = last_sr - ctx_mean

        # Context audio averages (only for contrast features to save time)
        for af in AUDIO_FEATURES:
            am = audio_dicts[af]
            vals = [am.get(t, None) for t in ctx]
            vals = [v for v in vals if v is not None]
            cols[f"ctx_avg_{af}"][i] = np.mean(vals) if vals else 0.0

        for af in CONTRAST_FEATURES:
            cols[f"contrast_{af}"][i] = cols[f"last_{af}"][i] - cols[f"ctx_avg_{af}"][i]

        cols["position_in_session"][i] = len(tids)
        cols["position_ratio"][i] = len(tids) / sl if sl > 0 else 1.0

        # Interactions
        cols["skip_rate_x_track_skip"][i] = cols["skip_rate_session"][i] * last_sr
        cols["momentum_x_track_skip"][i] = cols["skip_rate_last_3"][i] * last_sr

        # Temporal features
        if ts_col is not None:
            try:
                ts = pd.Timestamp(ts_col[i])
                cols["hour_of_day"][i] = ts.hour
                cols["is_weekend"][i] = 1.0 if ts.dayofweek >= 5 else 0.0
            except Exception:
                pass

    result = pd.DataFrame(cols)
    result["session_id"] = session_ids
    return result, labels


def add_user_features_to_sessions(session_features, sessions_df, all_users,
                                  user_session_stats=None):
    """Join user-level features onto session rows."""
    session_to_user = sessions_df.set_index("session_id")["user_id"].to_dict()
    session_features["user_id"] = session_features["session_id"].map(session_to_user)

    user_cols = ["user_id", "avg_skip_pct", "total_profit", "age",
                 "play_count", "unique_song_count", "liked_song_count"]
    available = [c for c in user_cols if c in all_users.columns]
    user_feats = all_users[available].copy()

    if "subscriber_type" in all_users.columns:
        user_feats["is_premium"] = (all_users["subscriber_type"] == "premium").astype(int)

    merged = session_features.merge(user_feats, on="user_id", how="left", suffixes=("", "_user"))

    if user_session_stats is not None:
        merged = merged.merge(user_session_stats, on="user_id", how="left")
        for c in user_session_stats.columns:
            if c != "user_id":
                merged[c] = merged[c].fillna(0)

    return merged


# ═══════════════════════════════════════════════════════════════════════════════
# Task 2 Features
# ═══════════════════════════════════════════════════════════════════════════════

def build_user_features(users_df, tracks_df, user_session_stats=None):
    df = users_df.copy()
    df["is_premium"] = (df["subscriber_type"] == "premium").astype(int)
    df["profit_per_play"] = df["total_profit"] / df["play_count"].clip(lower=1)
    df["skip_adjusted_profit"] = df["total_profit"] * (1 - df["avg_skip_pct"])
    df["engagement_score"] = df["play_count"] * (1 - df["avg_skip_pct"])
    df["log_play_count"] = np.log1p(df["play_count"])
    df["log_profit"] = np.sign(df["total_profit"]) * np.log1p(np.abs(df["total_profit"]))
    df["song_diversity"] = df["unique_song_count"] / df["play_count"].clip(lower=1)
    df["like_rate"] = df["liked_song_count"] / df["unique_song_count"].clip(lower=1)
    df["likes_per_play"] = df["liked_song_count"] / df["play_count"].clip(lower=1)
    df["age_squared"] = df["age"] ** 2
    df["age_log"] = np.log1p(df["age"])
    df["premium_play_count"] = df["is_premium"] * df["play_count"]
    df["premium_profit"] = df["is_premium"] * df["total_profit"]
    df["expected_profit_premium"] = 60 - 0.028 * df["play_count"]
    df["expected_profit_base"] = 0.079 * 0.50 * df["play_count"]
    df["expected_profit"] = np.where(df["is_premium"] == 1,
                                     df["expected_profit_premium"],
                                     df["expected_profit_base"])
    df["profit_residual"] = df["total_profit"] - df["expected_profit"]
    df["skip_x_plays"] = df["avg_skip_pct"] * df["play_count"]
    df["skip_x_profit"] = df["avg_skip_pct"] * df["total_profit"]
    df["diversity_x_likes"] = df["song_diversity"] * df["liked_song_count"]
    df["engagement_x_likes"] = df["engagement_score"] * df["likes_per_play"]

    if "country" in df.columns:
        df["country_freq"] = df["country"].map(df["country"].value_counts())
    if "gender" in df.columns:
        df["gender_encoded"] = df["gender"].map({"M": 0, "F": 1}).fillna(2).astype(int)

    if user_session_stats is not None:
        df = df.merge(user_session_stats, on="user_id", how="left")
        for c in user_session_stats.columns:
            if c != "user_id":
                df[c] = df[c].fillna(0)
    return df


def get_user_feature_columns(include_session_stats=False):
    cols = [
        "avg_skip_pct", "total_profit", "age", "play_count",
        "unique_song_count", "liked_song_count", "is_premium",
        "profit_per_play", "skip_adjusted_profit", "engagement_score",
        "log_play_count", "log_profit",
        "song_diversity", "like_rate", "likes_per_play",
        "age_squared", "age_log",
        "premium_play_count", "premium_profit",
        "expected_profit", "profit_residual",
        "skip_x_plays", "skip_x_profit", "diversity_x_likes", "engagement_x_likes",
        "country_freq", "gender_encoded",
    ]
    if include_session_stats:
        cols += [
            "user_n_sessions", "user_avg_sess_len", "user_median_sess_len",
            "user_max_sess_len",
            "user_avg_sess_skip_rate", "user_std_sess_skip_rate",
            "user_min_sess_skip_rate", "user_max_sess_skip_rate",
            "user_total_skips", "user_total_tracks",
            "user_last_song_skip_rate",
            "user_skip_rate_range", "user_skip_per_session",
        ]
    return cols
