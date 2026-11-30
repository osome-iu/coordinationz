import pandas as pd
import pytest

from coordinationz.preprocess_utilities import loadPreprocessedData, preprocessIOData


@pytest.mark.parametrize("keep_all_columns", [False, True])
@pytest.mark.parametrize(
    ("optional_fields", "expected_mentions", "expected_timestamps"),
    [
        pytest.param(
            {
                "mentions": ["['primary']", None],
                "user_mentions": ["['ignored']", "['alternate']"],
                "created_at": ["Fri Jul 31 23:56:25 -0400 2020", None],
                "tweet_time": ["2014-07-17 00:36", "2020-08-01T04:30:00Z"],
            },
            [["primary"], ["alternate"]],
            ["2020-08-01 03:56:25", "2020-08-01 04:30:00"],
            id="primary-then-fallback",
        ),
        pytest.param(
            {
                "mentions": ["['primary']", None],
                "created_at": ["Fri Jul 31 23:56:25 +0000 2020", "2020-08-01T04:30:00Z"],
            },
            [["primary"], []],
            ["2020-07-31 23:56:25", "2020-08-01 04:30:00"],
            id="primary-only",
        ),
        pytest.param(
            {
                "user_mentions": [None, "['alternate']"],
                "tweet_time": ["2014-07-17 00:36", "2020-08-01T04:30:00Z"],
            },
            [[], ["alternate"]],
            ["2014-07-17 00:36:00", "2020-08-01 04:30:00"],
            id="fallback-only",
        ),
        pytest.param({}, [[], []], [None, None], id="neither-column"),
    ],
)
def test_legacy_pickle_optional_columns(
    tmp_path, keep_all_columns, optional_fields, expected_mentions, expected_timestamps
):
    source = tmp_path / "io"
    source.mkdir()
    posts = pd.DataFrame({
        "tweetid": ["01", "02"],
        "userid": ["001", "002"],
        "tweet_text": ["original", "repost"],
        "hashtags": ["['one', 'two']", "[]"],
        "urls": ["['hash']", "[]"],
        "is_retweet": [False, True],
        "in_reply_to_tweetid": [None, None],
        "in_reply_to_userid": [None, None],
        "quoted_tweet_tweetid": [None, None],
        "retweet_tweetid": [None, "01"],
        "retweet_userid": [None, "001"],
        "language": ["en", "en"],
        **optional_fields,
    })
    posts.to_pickle(source / "campaign_io.pkl.gz")
    preprocessIOData(
        "campaign", tmp_path, tmp_path / "campaign.csv", flavors=("io",),
        keepAllColumns=keep_all_columns,
    )
    normalized = loadPreprocessedData("campaign", config={"paths": {"PREPROCESSED_DATASETS": tmp_path}})

    assert normalized.user_id.tolist() == ["001", "002"]
    assert normalized.tweet_id.tolist() == ["01", "02"]
    assert normalized.category.tolist() == ["io", "io"]
    assert normalized.tweet_type.tolist() == ["tweet", "retweet"]
    assert normalized.linked_tweet.iloc[1] == "01"
    assert normalized.linked_tweet_user_id.iloc[1] == "001"
    assert normalized.hashtags.tolist() == [["one", "two"], []]
    assert normalized.urls.tolist() == [["hash"], []]
    assert normalized.mentioned_users.tolist() == expected_mentions
    assert ("data_language" in normalized) == keep_all_columns
    assert {"data_user_mentions", "data_tweet_time"}.isdisjoint(normalized.columns)
    timestamps = pd.to_datetime(normalized.created_at, format="mixed", utc=True)
    pd.testing.assert_index_equal(
        pd.DatetimeIndex(timestamps).rename(None),
        pd.to_datetime(expected_timestamps, format="mixed", utc=True),
        exact=False,
    )
