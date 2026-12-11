"""KuaiRand (Gao et al., CIKM 2022): what the Zenodo record holds and what its README says.

Sources: Zenodo record 10439422 (CC BY 4.0) for the archives' sizes and MD5s (the record's API,
2026-12-11; Zenodo publishes no SHA-256), and the dataset's README (github.com/chongminggao/
KuaiRand at f8dbf667, 2026-01-06; that repository itself is CC BY-SA 4.0) for the file names,
the columns, the label definitions and the statistics. Nothing here has been measured on the
data: `ml.deep_ranker.download` checks the unpacked files against it and records what it finds.

Three versions, all from Kuaishou's app between 2022-04-08 and 2022-05-08:
  * 27K: 27,285 users and 32,038,725 videos; 322,278,385 exposures by the standard
    recommendation policies, 1,186,059 random ones (04-22 .. 05-08). 46 GB unpacked;
  * 1K: 1,000 of those users drawn at random, and only their videos: 11,713,045 + 43,028;
  * Pure: every user, but only the 7,583 videos of the random-exposure pool: 1,436,609 +
    1,186,059.

Every log row is one exposure. The three labels of the ranker (README definitions):
  * is_click: a click in the two-column UI; in the single-column UI a "valid play",
    play_time_ms >= duration_ms if duration_ms <= 7 s, else play_time_ms > 7 s;
  * long_view: play_time_ms >= duration_ms if duration_ms <= 18 s, else play_time_ms >= 18 s;
  * is_like: the user pressed like.
`is_rand` = 1 marks a video the random intervention put in place of the recommended one; the
`log_random_*` file holds those exposures (unbiased by the recommender, for evaluation).

The video_features_statistic files are per-video averages over the whole month the logs cover,
evaluation days included: features taken from them would leak the labels.
"""

from __future__ import annotations

from dataclasses import dataclass

RECORD_URL = "https://zenodo.org/records/10439422"
README_COMMIT = "f8dbf6678b3c9594050e3e813aeff0c942260ec4"

LABELS = ("is_click", "long_view", "is_like")

LOG_COLUMNS = (
    "user_id",
    "video_id",
    "date",  # yyyymmdd
    "hourmin",  # hhmm
    "time_ms",
    "is_click",
    "is_like",
    "is_follow",
    "is_comment",
    "is_forward",
    "is_hate",
    "long_view",
    "play_time_ms",
    "duration_ms",
    "profile_stay_time",
    "comment_stay_time",
    "is_profile_enter",
    "is_rand",
    "tab",  # the scenario, 0..14
)
USER_COLUMNS = (
    "user_id",
    "user_active_degree",
    "is_lowactive_period",
    "is_live_streamer",
    "is_video_author",
    "follow_user_num",
    "follow_user_num_range",
    "fans_user_num",
    "fans_user_num_range",
    "friend_user_num",
    "friend_user_num_range",
    "register_days",
    "register_days_range",
    *(f"onehot_feat{i}" for i in range(18)),
)
VIDEO_BASIC_COLUMNS = (
    "video_id",
    "author_id",
    "video_type",
    "upload_dt",
    "upload_type",
    "visible_status",
    "video_duration",
    "server_width",
    "server_height",
    "music_id",
    "music_type",
    "tag",  # comma-separated category ids, e.g. "12,65"
)
VIDEO_STATISTIC_COLUMNS = (
    "video_id",
    "counts",
    "show_cnt",
    "show_user_num",
    "play_cnt",
    "play_user_num",
    "play_duration",
    "complete_play_cnt",
    "complete_play_user_num",
    "valid_play_cnt",
    "valid_play_user_num",
    "long_time_play_cnt",
    "long_time_play_user_num",
    "short_time_play_cnt",
    "short_time_play_user_num",
    "play_progress",
    "comment_stay_duration",
    "like_cnt",
    "like_user_num",
    "click_like_cnt",
    "double_click_cnt",
    "cancel_like_cnt",
    "cancel_like_user_num",
    "comment_cnt",
    "comment_user_num",
    "direct_comment_cnt",
    "reply_comment_cnt",
    "delete_comment_cnt",
    "delete_comment_user_num",
    "comment_like_cnt",
    "comment_like_user_num",
    "follow_cnt",
    "follow_user_num",
    "cancel_follow_cnt",
    "cancel_follow_user_num",
    "share_cnt",
    "share_user_num",
    "download_cnt",
    "download_user_num",
    "report_cnt",
    "report_user_num",
    "reduce_similar_cnt",
    "reduce_similar_user_num",
    "collect_cnt",
    "collect_user_num",
    "cancel_collect_cnt",
    "cancel_collect_user_num",
    "direct_comment_user_num",
    "reply_comment_user_num",
    "share_all_cnt",
    "share_all_user_num",
    "outsite_share_all_cnt",
)

# Kinds of file and their columns; a version lists its files of each kind.
COLUMNS = {
    "standard_log": LOG_COLUMNS,
    "random_log": LOG_COLUMNS,
    "user_features": USER_COLUMNS,
    "video_basic": VIDEO_BASIC_COLUMNS,
    "video_statistic": VIDEO_STATISTIC_COLUMNS,
}


@dataclass(frozen=True)
class Archive:
    name: str
    size: int  # bytes
    md5: str
    sha256: str | None = None  # pinned once a verified download has printed it

    @property
    def url(self) -> str:
        return f"{RECORD_URL}/files/{self.name}"


@dataclass(frozen=True)
class Version:
    key: str  # "1K", "27K", "Pure"
    archive: Archive
    unpacked_bytes: int  # the README's size of the data, for the free-space check
    files: dict[str, tuple[str, ...]]  # kind -> paths under the version's directory
    standard_rows: int  # README statistics: exposures of the standard policies
    random_rows: int  # ... of the random policy
    users: int

    @property
    def directory(self) -> str:
        return f"KuaiRand-{self.key}"

    def paths(self) -> list[tuple[str, str]]:
        """(kind, path) of every CSV of the version, in the order of COLUMNS."""
        return [(kind, p) for kind in COLUMNS for p in self.files.get(kind, ())]


def _files(suffix: str, standard_parts: int = 1, statistic_parts: int = 1) -> dict:
    def parts(stem: str, n: int) -> tuple[str, ...]:
        if n == 1:
            return (f"data/{stem}_{suffix}.csv",)
        return tuple(f"data/{stem}_{suffix}_part{i}.csv" for i in range(1, n + 1))

    return {
        "standard_log": parts("log_standard_4_08_to_4_21", standard_parts)
        + parts("log_standard_4_22_to_5_08", standard_parts),
        "random_log": parts("log_random_4_22_to_5_08", 1),
        "user_features": parts("user_features", 1),
        "video_basic": parts("video_features_basic", 1),
        "video_statistic": parts("video_features_statistic", statistic_parts),
    }


VERSIONS = {
    v.key: v
    for v in (
        Version(
            "1K",
            Archive(
                "KuaiRand-1K.tar.gz",
                1_135_436_720,
                "6b0b9c8222d67fcd4c676218edca3f1f",
                "dfaafbb5fd16e9e6d2f9a6adaa4ea25df20a14bc26a90961c136e26c00a7bb2c",
            ),
            unpacked_bytes=4_300_000_000,
            files=_files("1k"),
            standard_rows=11_713_045,
            random_rows=43_028,
            users=1_000,
        ),
        Version(
            "27K",
            Archive(
                "KuaiRand-27K.tar.gz",
                9_892_191_178,
                "3e3c799a24e2d23a4d2c757fbf9adf59",
                "b8a8a5b777e564202cff6b96676959ee0d6baccc7ad7376bcb4af6767362d41b",
            ),
            unpacked_bytes=46_000_000_000,
            files=_files("27k", standard_parts=2, statistic_parts=3),
            standard_rows=322_278_385,
            random_rows=1_186_059,
            users=27_285,
        ),
        Version(
            "Pure",
            Archive(
                "KuaiRand-Pure.tar.gz",
                47_432_272,
                "0820331067a3784d9691136f772b35a7",
                "c814bf6f3624c0cfae83c57de3df26b2ed206e5c57bab4c4dcbfabbabe20cbf0",
            ),
            unpacked_bytes=194_000_000,
            files=_files("pure"),
            standard_rows=1_436_609,
            random_rows=1_186_059,
            users=27_285,
        ),
    )
}
