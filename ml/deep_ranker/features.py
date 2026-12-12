"""Features of an exposure for the KuaiRand rankers (design §24.2): what is known when it is shown.

  context  tab, hour (hourmin // 100): categories; log1p of duration_ms / 1000
  user     users.parquet: user_active_degree, is_live_streamer, is_video_author, onehot_feat0..17
           as categories; log1p of follow_user_num, fans_user_num, friend_user_num, register_days
  video    videos.parquet: video_type, upload_type, visible_status, music_type and the first tag
           as categories; the age in days at the exposure (date - upload_dt), server_height /
           server_width
  counts   the user's and the video's exposures in the standard log on the days before the
           exposure's day (history days included) and their positives of each label (kept raw for
           the historical-rate baseline); as features log1p(exposures) and the log-odds of the
           rate (positives + 10 x prior) / (exposures + 10), the prior being the label's rate on
           the history days (log-odds: a linear model gets the rates on its own scale)
  clicks   for the deep model's target attention (`Clicks`): the user's last SEQ_LEN clicked
           videos in the standard log on the days before the exposure's day, in time order

Categories are integer codes: the table's values in sorted order, -1 = missing. Not used: what
the exposure led to (play time, stay times, follows, comments, ...), video_features_statistic
(whole-month averages: leakage), the ids. Counts come from the standard log only: random
exposures are evaluation rows, never history.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ml.deep_ranker import kuairand as kr
from ml.deep_ranker import split as sp

STRENGTH = 10.0  # pseudo-exposures behind the rate features' prior
SEQ_LEN = 50  # clicked videos in the deep model's behaviour sequence
DAY_BITS = 20  # days since 1970 < 2**20
LOG_COLUMNS = ("user_id", "video_id", "date", "hourmin", "duration_ms", "tab", *kr.LABELS)
USER_CATEGORIES = (
    "user_active_degree",
    "is_live_streamer",
    "is_video_author",
    *(f"onehot_feat{i}" for i in range(18)),
)
USER_NUMBERS = ("follow_user_num", "fans_user_num", "friend_user_num", "register_days")
VIDEO_CATEGORIES = ("video_type", "upload_type", "visible_status", "music_type", "tag")
CATEGORICAL = ("tab", "hour", *USER_CATEGORIES, *VIDEO_CATEGORIES)
WHO = ("user", "video")
RATES = tuple(f"{who}_{label}_logit" for who in WHO for label in kr.LABELS)
NUMERIC = ("duration", *USER_NUMBERS, "age_days", "aspect", "user_n_log", "video_n_log", *RATES)
COUNTS = tuple(f"{who}_{c}" for who in WHO for c in ("n", *kr.LABELS))  # raw, not features


def days(yyyymmdd: np.ndarray) -> np.ndarray:
    """Days since 1970-01-01 of yyyymmdd integers."""
    uniq, inv = np.unique(np.asarray(yyyymmdd), return_inverse=True)
    epoch = date(1970, 1, 1).toordinal()
    ordinal = [date(d // 10000, d // 100 % 100, d % 100).toordinal() - epoch for d in uniq.tolist()]
    return np.asarray(ordinal, np.int64)[inv]


class Counts:
    """A key's (user's or video's) exposures and positives of each label per day, looked up as of
    a day: the sum over the days before it."""

    def __init__(self, key: np.ndarray, day: np.ndarray, labels: np.ndarray):
        self.keys, inv = np.unique((key.astype(np.int64) << DAY_BITS) | day, return_inverse=True)
        per_day = np.stack(
            [np.bincount(inv, minlength=len(self.keys)).astype(np.float64)]
            + [np.bincount(inv, weights=labels[:, j], minlength=len(self.keys)) for j in range(labels.shape[1])],
            axis=1,
        )  # fmt: skip
        total = np.cumsum(per_day, axis=0)
        owner = self.keys >> DAY_BITS
        first = np.r_[True, owner[1:] != owner[:-1]]
        self.cum = total - (total - per_day)[first][np.cumsum(first) - 1]  # within each key

    def before(self, key: np.ndarray, day: np.ndarray) -> np.ndarray:
        """(n, 1 + labels): exposures and positives of `key` on the days before `day`."""
        key = key.astype(np.int64)
        i = np.searchsorted(self.keys, (key << DAY_BITS) | day, side="left") - 1
        j = np.maximum(i, 0)
        found = (i >= 0) & ((self.keys[j] >> DAY_BITS) == key)
        return np.where(found[:, None], self.cum[j], 0.0)


class Clicks:
    """Each user's clicked videos (standard log, is_click = 1) in time order: the behaviour
    sequence of the deep model's target attention, cut at a day like the counts."""

    def __init__(self, user: np.ndarray, video: np.ndarray, day: np.ndarray, time_ms: np.ndarray):
        order = np.lexsort((time_ms, day, user))
        self.keys = (user[order].astype(np.int64) << DAY_BITS) | day[order]
        self.videos = video[order]

    def before(self, user: np.ndarray, day: np.ndarray, length: int = SEQ_LEN) -> np.ndarray:
        """(n, length): the user's last `length` clicked videos on the days before `day`,
        oldest first, right-aligned; -1 where there are fewer."""
        user = user.astype(np.int64)
        end = np.searchsorted(self.keys, (user << DAY_BITS) | day, side="left")
        start = np.searchsorted(self.keys, user << DAY_BITS, side="left")
        idx = end[:, None] - length + np.arange(length)
        ok = idx >= start[:, None]
        return np.where(ok, self.videos[np.where(ok, idx, 0)], -1)


@dataclass
class Tables:
    users: pd.DataFrame  # by user_id: codes and numbers
    videos: pd.DataFrame  # by video_id: codes, upload day, aspect


def _codes(s: pd.Series) -> np.ndarray:
    return pd.factorize(s, sort=True)[0].astype(np.int32)


def tables(prepared: Path) -> Tables:
    u = pq.read_table(prepared / "users.parquet").to_pandas()
    users = pd.DataFrame({c: _codes(u[c]) for c in USER_CATEGORIES}, index=u["user_id"])
    for c in USER_NUMBERS:
        users[c] = np.log1p(u[c].to_numpy(np.float64).clip(min=0)).astype(np.float32)
    v = pq.read_table(prepared / "videos.parquet").to_pandas()
    v["tag"] = v["tag"].str.split(",", n=1).str[0]
    videos = pd.DataFrame({c: _codes(v[c]) for c in VIDEO_CATEGORIES}, index=v["video_id"])
    upload = pd.to_datetime(v["upload_dt"], format="%Y-%m-%d", errors="coerce")
    videos["upload_day"] = ((upload - pd.Timestamp("1970-01-01")).dt.days).to_numpy(np.float64)
    width = v["server_width"].to_numpy(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        videos["aspect"] = np.where(width > 0, v["server_height"].to_numpy(np.float64) / width, np.nan)  # fmt: skip
    return Tables(users.sort_index(), videos.sort_index())


def _lookup(table: pd.DataFrame, ids: np.ndarray) -> pd.DataFrame:
    """The table's rows for ids (in their order); ids missing from it get -1 codes and NaN."""
    idx = table.index.to_numpy()
    pos = np.searchsorted(idx, ids)
    found = idx[np.minimum(pos, len(idx) - 1)] == ids
    out = table.iloc[np.where(found, pos, 0)].reset_index(drop=True)
    if not found.all():
        for c in out.columns:
            out.loc[~found, c] = -1 if out[c].dtype.kind == "i" else np.nan
    return out


@dataclass
class History:
    users: Counts
    videos: Counts
    clicks: Clicks
    prior: np.ndarray  # (labels,) the rates on the history days


def history(prepared: Path, split: sp.Split) -> History:
    t = sp.read(prepared, "standard", split.first, split.last, ("user_id", "video_id", "date", "time_ms", *kr.LABELS))  # fmt: skip
    yyyymmdd = t["date"].to_numpy()
    day = days(yyyymmdd)
    user, video = t["user_id"].to_numpy(), t["video_id"].to_numpy()
    labels = np.stack([t[c].to_numpy().astype(np.float64) for c in kr.LABELS], axis=1)
    lo, hi = split.ranges()["history"]
    prior = labels[(yyyymmdd >= lo) & (yyyymmdd <= hi)].mean(0)
    click = labels[:, kr.LABELS.index("is_click")] == 1
    return History(
        Counts(user, day, labels),
        Counts(video, day, labels),
        Clicks(user[click], video[click], day[click], t["time_ms"].to_numpy()[click]),
        prior,
    )


def frame(prepared: Path, log: str, lo: int, hi: int, tab: Tables, hist: History) -> pd.DataFrame:
    """The exposures of `log` from lo to hi (yyyymmdd, inclusive): ids, date, labels, CATEGORICAL
    (int32 codes), NUMERIC (float32) and COUNTS."""
    t = sp.read(prepared, log, lo, hi, LOG_COLUMNS)
    user, video = t["user_id"].to_numpy(), t["video_id"].to_numpy()
    yyyymmdd = t["date"].to_numpy()
    day = days(yyyymmdd)
    df = pd.DataFrame({"user_id": user, "video_id": video, "date": yyyymmdd})
    for c in kr.LABELS:
        df[c] = t[c].to_numpy().astype(np.int8)
    df["tab"] = t["tab"].to_numpy().astype(np.int32)
    df["hour"] = (t["hourmin"].to_numpy() // 100).astype(np.int32)
    duration = t["duration_ms"].to_numpy().astype(np.float64).clip(min=0)
    df["duration"] = np.log1p(duration / 1000).astype(np.float32)
    users, videos = _lookup(tab.users, user), _lookup(tab.videos, video)
    for c in USER_CATEGORIES + USER_NUMBERS + VIDEO_CATEGORIES:
        df[c] = (users if c in tab.users.columns else videos)[c].to_numpy()
    df["age_days"] = (day - videos["upload_day"].to_numpy()).astype(np.float32)
    df["aspect"] = videos["aspect"].to_numpy(np.float32)
    for who, counts, key in (("user", hist.users, user), ("video", hist.videos, video)):
        c = counts.before(key, day)
        df[f"{who}_n"] = c[:, 0].astype(np.float32)
        df[f"{who}_n_log"] = np.log1p(c[:, 0]).astype(np.float32)
        for j, label in enumerate(kr.LABELS):
            df[f"{who}_{label}"] = c[:, 1 + j].astype(np.float32)
            rate = (c[:, 1 + j] + STRENGTH * hist.prior[j]) / (c[:, 0] + STRENGTH)
            df[f"{who}_{label}_logit"] = np.log(rate / (1 - rate)).astype(np.float32)
    return df
