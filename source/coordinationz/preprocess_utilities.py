"""Read and normalize the benchmark input files."""

import ast
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from . import config


def loadPreprocessedData(dataName,config=config,**kwargs):

    dtype={
        "tweet_id": str,
        "user_id": str,
        "tweet_type": str,
        "text": str,
        # "creation_date": str,
        "linked_tweet": str,
        "linked_tweet_user_id": str,
        "urls": str,
        "hashtags": str,
        "mentioned_users": str,
        
        "category": str,
    }

    # if dtype in kwargs, merge with existing dtype
    if("dtype" in kwargs):
        dtype.update(kwargs["dtype"])
        del kwargs["dtype"]

    preprocessedFilePath = Path(config["paths"]["PREPROCESSED_DATASETS"])/(dataName+".csv")

    df = pd.read_csv(preprocessedFilePath, dtype=dtype,
                     escapechar='\\',
                     encoding='utf-8',
                     quoting=csv.QUOTE_NONNUMERIC,
                     **kwargs)

    df["hashtags"] = df["hashtags"].apply(ast.literal_eval)
    df["mentioned_users"] = df["mentioned_users"].apply(ast.literal_eval)
    df["urls"] = df["urls"].apply(ast.literal_eval)

    return df


def preprocessIOData(dataName,dataPath, preprocessedFilePath, flavors=("io", "control"), keepAllColumns=False):
    
    print("Reading Data...")
    datasets = {}
    for flavor in flavors:
        print(f"Reading flavor {flavor}...")
        expectedLocation = dataPath/flavor/f'{dataName}_{flavor}.pkl.gz'
        if(not expectedLocation.exists()):
            print(f"File {expectedLocation} does not exist.")
            expectedLocation = dataPath/flavor/f'{dataName}.pkl.gz'
        if(not expectedLocation.exists()):
            print(f"File {expectedLocation} does not exist. Skipping flavor {flavor}.")
            continue
        datasets[flavor] = pd.read_pickle(expectedLocation,
                                          compression='gzip')
        datasets[flavor]["category"] = flavor

    if not datasets:
        raise FileNotFoundError(f"No inputs for {dataName} under {dataPath}")

    print("Combining datasets...")
    # concatenate 
    df = pd.concat(datasets.values(), ignore_index=True)
    

    print(f"Normalizing attributes...")
    df = df.add_prefix("data_")

    remapAttributes = {
        "tweetid": "tweet_id", # string
        # "screen_name": "user_id", # string
        "userid": "user_id", # string
        "tweet_type": "tweet_type", # string
        "tweet_text": "text", # string
        "created_at": "created_at", # datetime
        "linked_tweet": "linked_tweet", #retweet/quote/etc/ #string
        "linked_tweet_user_id": "linked_tweet_user_id", #string
        "urls": "urls", #list of strings
        "hashtags": "hashtags", #list of strings
        "mentions": "mentioned_users", #list of strings
        "category": "category"
    }


    # merge mentions and user_mentions
    if "data_mentions" in df.columns:
        df["data_mentions"] = df["data_mentions"].combine_first(df["data_user_mentions"])
    else:
        df["data_mentions"] = df["data_user_mentions"]

    # same for data_tweet_time but that format: 2014-07-17 00:36
    df["data_tweet_time"] = pd.to_datetime(df["data_tweet_time"], format="mixed", dayfirst=False, utc=True)

    if "data_created_at" in df.columns:
        # created_at data format: Fri Jul 31 23:56:25 +0000 2020
        df["data_created_at"] = pd.to_datetime(df["data_created_at"], format="mixed", dayfirst=False, utc=True)

        # merge the data_creation_date and data_tweet_time
        df["data_created_at"] = df["data_created_at"].combine_first(df["data_tweet_time"])
    else:
        df["data_created_at"] = df["data_tweet_time"]

    # normalize hashtags (string mixed with lists)
    # use evaluate literal if it is a string
    # set nan to ""
    df["data_hashtags"] = df["data_hashtags"].fillna("[]")
    df["data_hashtags"] = df["data_hashtags"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)

    df["data_urls"] = df["data_urls"].fillna("[]")
    df["data_urls"] = df["data_urls"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)

    df["data_mentions"] = df["data_mentions"].fillna("[]")
    df["data_mentions"] = df["data_mentions"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
    
    # replace None in quoted_tweet_tweetid, in_reply_to_tweetid, and retweet_tweetid with NaN
    df["data_in_reply_to_tweetid"] = df["data_in_reply_to_tweetid"].replace({None: pd.NA})
    df["data_quoted_tweet_tweetid"] = df["data_quoted_tweet_tweetid"].replace({None: pd.NA})
    df["data_retweet_tweetid"] = df["data_retweet_tweetid"].replace({None: pd.NA})
    df["data_in_reply_to_tweetid"] = df["data_in_reply_to_tweetid"].replace({"None": pd.NA})
    df["data_quoted_tweet_tweetid"] = df["data_quoted_tweet_tweetid"].replace({"None": pd.NA})
    df["data_retweet_tweetid"] = df["data_retweet_tweetid"].replace({"None": pd.NA})

    # repeat for userid
    df["data_in_reply_to_userid"] = df["data_in_reply_to_userid"].replace({None: pd.NA})
    df["data_retweet_userid"] = df["data_retweet_userid"].replace({None: pd.NA})
    df["data_in_reply_to_userid"] = df["data_in_reply_to_userid"].replace({"None": pd.NA})
    df["data_retweet_userid"] = df["data_retweet_userid"].replace({"None": pd.NA})

    

    df["data_tweet_type"] = "tweet"
    # tweet_type = "retweet" when is_retweet 
    # tweet_type = "quote" when quoted_tweet_tweetid is not NaN
    # tweet_type = "reply" when in_reply_to_tweetid is not NaN
    df.loc[df["data_is_retweet"], "data_tweet_type"] = "retweet"
    df.loc[~df["data_quoted_tweet_tweetid"].isna(), "data_tweet_type"] = "quote"
    df.loc[~df["data_in_reply_to_tweetid"].isna(), "data_tweet_type"] = "reply"

    # merge in_reply_to_tweetid, quoted_tweet_tweetid and data_retweet_tweetid into linked_tweet
    
    df["data_linked_tweet"] = df["data_in_reply_to_tweetid"].combine_first(df["data_quoted_tweet_tweetid"]).combine_first(df["data_retweet_tweetid"])
    df["data_linked_tweet_user_id"] = df["data_in_reply_to_userid"].combine_first(df["data_retweet_userid"])

    # add suffix data_ to keys
    remapAttributes = {f"data_{k}": f"{v}" for k, v in remapAttributes.items()}
    df = df.rename(columns=remapAttributes)
        # delete redundant columns

    if(keepAllColumns):
        print(f"Removing redundant columns...")
        df = df.drop(columns=[
            "data_in_reply_to_tweetid",
            "data_quoted_tweet_tweetid",
            "data_retweet_tweetid",
            "data_in_reply_to_userid",
            "data_retweet_userid",
            "data_tweet_time",
            "data_is_retweet",
            "data_tweet_time",
            "data_user_mentions"
        ])
    else:
        print(f"Removing columns not needed for analysis...")
        # drop all columns starting with data_
        df = df.filter(regex='^(?!data_)')

    print("Saving to CSV...")
    for column in ("hashtags", "urls", "mentioned_users"):
        df[column] = df[column].map(lambda values: repr(list(values)))
    df.to_csv(preprocessedFilePath, index=False,
                escapechar='\\',
                encoding='utf-8',
                quoting=csv.QUOTE_NONNUMERIC)


BENCHMARK_COLUMNS = (
    "postid", "accountid", "post_text", "is_repost", "is_control",
    "in_reply_to_postid", "reposted_postid", "hashtags", "urls", "account_mentions",
)


def _benchmark_list(value):
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        return ast.literal_eval(value) if value.startswith("[") else [value]
    return [] if value is None or value is pd.NA or isinstance(value, float) else list(value)


def _benchmark_batches(path):
    if path.suffix.lower() == ".parquet":
        from pyarrow.parquet import ParquetFile

        with ParquetFile(path) as source:
            missing = set(BENCHMARK_COLUMNS).difference(source.schema_arrow.names)
            if missing:
                raise ValueError(f"{path}: missing benchmark columns {', '.join(sorted(missing))}")
            for batch in source.iter_batches(batch_size=250_000, columns=list(BENCHMARK_COLUMNS)):
                yield batch.to_pandas()
    else:
        with pd.read_csv(path, dtype="string", usecols=list(BENCHMARK_COLUMNS),
                         keep_default_na=False, na_values=[""], chunksize=250_000) as source:
            yield from source


def _normalize_benchmark_batch(posts):
    output = posts[["postid", "accountid", "post_text", "hashtags", "urls", "account_mentions"]].rename(
        columns={"postid": "tweet_id", "accountid": "user_id",
                 "post_text": "text", "account_mentions": "mentioned_users"}
    )
    for column in ("tweet_id", "user_id"):
        output[column] = output[column].astype("string")
        if output[column].isna().any():
            raise ValueError(f"Missing benchmark identifier in {column}")
    for column in ("hashtags", "urls", "mentioned_users"):
        output[column] = output[column].map(lambda value: repr(_benchmark_list(value)))

    flags = {}
    for column in ("is_repost", "is_control"):
        values = posts[column].astype("string").str.strip().str.lower().map(
            {"true": True, "false": False, "1": True, "0": False}
        )
        if values.isna().any():
            raise ValueError(f"Expected boolean values in {column}")
        flags[column] = values.astype(bool)

    replies = posts["in_reply_to_postid"].astype("string").replace("", pd.NA)
    reposts = posts["reposted_postid"].astype("string").replace("", pd.NA)
    output["tweet_type"] = "tweet"
    output.loc[flags["is_repost"], "tweet_type"] = "retweet"
    output.loc[replies.notna(), "tweet_type"] = "reply"
    output["linked_tweet"] = replies.combine_first(reposts)
    output["category"] = flags["is_control"].map({True: "control", False: "io"})
    return output


def preprocessBenchmarkData(input_path, destination):
    """Normalize one campaign export, optionally split across multiple files."""
    inputs = [input_path] if isinstance(input_path, (str, Path)) else input_path
    destination = Path(destination)

    with NamedTemporaryFile(mode="w", dir=destination.parent, delete=False,
                            encoding="utf-8", newline="") as handle:
        temporary = Path(handle.name)
        wrote_header = False
        try:
            for path in map(Path, inputs):
                for posts in _benchmark_batches(path):
                    normalized = _normalize_benchmark_batch(posts)
                    normalized.to_csv(handle, header=not wrote_header, index=False,
                                      escapechar="\\", quoting=csv.QUOTE_NONNUMERIC)
                    wrote_header = True
            if not wrote_header:
                raise ValueError("The campaign files contain no data")
            handle.close()
            temporary.replace(destination)
        finally:
            handle.close()
            temporary.unlink(missing_ok=True)
