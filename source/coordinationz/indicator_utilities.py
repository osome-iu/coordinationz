"""Build and filter the bipartite occurrence lists used in the paper."""

from collections import Counter
from functools import lru_cache
import re

import pandas as pd
from tqdm.auto import tqdm

URL_PATTERN = re.compile(r'https?://\S+|www\.\S+')
MENTION_PATTERN = re.compile(r'@\w+')
DIGIT_PATTERN = re.compile(r'\d+')
HTML_PATTERN = re.compile(r'<.*?>')
HASHTAG_PATTERN = re.compile(r'#\w+')
EMOJI_PATTERN = re.compile("["
                       u"\U0001F600-\U0001F64F"
                       u"\U0001F300-\U0001F5FF"
                       u"\U0001F680-\U0001F6FF"
                       u"\U0001F700-\U0001F77F"
                       u"\U0001F780-\U0001F7FF"
                       u"\U0001F800-\U0001F8FF"
                       u"\U0001F900-\U0001F9FF"
                       u"\U0001FA00-\U0001FA6F"
                       u"\U0001FA70-\U0001FAFF"
                       u"\U00002702-\U000027B0"
                       u"\U000024C2-\U0001F251"
                       "]+", flags=re.UNICODE)
SPACY_DISABLED_COMPONENTS = ["parser", "ner", "textcat", "textcat_multilabel", "senter"]

@lru_cache(maxsize=1)
def _word_resources():
    import spacy
    from nltk.corpus import stopwords

    return (
        spacy.load("en_core_web_lg", disable=SPACY_DISABLED_COMPONENTS),
        frozenset(stopwords.words("english")),
    )


def filterUsersByMinActivities(df, minUserActivities=1, activityType="any"):
    if minUserActivities > 0:
        if(activityType == "any"):
            userActivityCount = df["user_id"].value_counts()
            usersWithMinActivities = set(userActivityCount[userActivityCount >= minUserActivities].index)
        elif("retweet" in activityType.lower()):
            userActivityCount = df[df["tweet_type"]=="retweet"]["user_id"].value_counts()
            usersWithMinActivities = set(userActivityCount[userActivityCount >= minUserActivities].index)
        elif("hashtag" in activityType.lower()):
            # len(hashtags) should be >0
            # should have at least 2 hashtags in the considered tweets.
            userActivityCount = df[df["hashtags"].apply(lambda x: len(x) > 1)]["user_id"].value_counts()
            usersWithMinActivities = set(userActivityCount[userActivityCount >= minUserActivities].index)
        elif("url" in activityType.lower()):
            # len(urls) should be >0
            userActivityCount = df[df["urls"].apply(lambda x: len(x) > 0)]["user_id"].value_counts()
            usersWithMinActivities = set(userActivityCount[userActivityCount >= minUserActivities].index)
        # TODO: include retweet users
        else:
            # activity not retweet
            userActivityCount = df["user_id"].value_counts()
            usersWithMinActivities = set(userActivityCount[userActivityCount >= minUserActivities].index)
        df = df[df["user_id"].isin(usersWithMinActivities)]
    return df

def obtainBipartiteEdgesRetweets(df):
    # keep only tweet_type == "retweet"
    # if linked_tweet or tweet_type or user_id are not in the dataframe, return an empty list
    if "linked_tweet" not in df or "tweet_type" not in df or "user_id" not in df:
        return []
    df = df[df["tweet_type"] == "retweet"]
    bipartiteEdges = df[["user_id","linked_tweet"]].apply(tuple, axis=1).tolist()
    return bipartiteEdges

def obtainBipartiteEdgesURLs(df,removeRetweets=True, removeQuotes=False, removeReplies=False):
    if "urls" not in df or "tweet_type" not in df or "user_id" not in df:
        return []
    if(removeRetweets):
        df = df[df["tweet_type"] != "retweet"]
    if(removeQuotes):
        df = df[df["tweet_type"] != "quote"]
    if(removeReplies):
        df = df[df["tweet_type"] != "reply"]
    # convert url strings that looks like lists to actual lists
    urls = df["urls"]
    users = df["user_id"]
    # keep only non-empty lists
    mask = urls.apply(lambda x: len(x) > 0)
    urls = urls[mask]
    users = users[mask]
    # create edges list users -> urls
    edges = [(user,url) for user,urlList in zip(tqdm(users,desc="Cleaning URLs..."),urls) for url in urlList]
    return edges

def obtainBipartiteEdgesHashtags(df,removeRetweets=True,removeQuotes=False,removeReplies=False):
    if "hashtags" not in df or "tweet_type" not in df or "user_id" not in df:
        return []
    
    if(removeRetweets):
        df = df[df["tweet_type"] != "retweet"]
    if(removeQuotes):
        df = df[df["tweet_type"] != "quote"]
    if(removeReplies):
        df = df[df["tweet_type"] != "reply"]

    # convert url strings that looks like lists to actual lists
    users = df["user_id"]
    hashtags = df["hashtags"]
    # keep only non-empty lists
    mask = hashtags.apply(lambda x: len(x) > 0)
    hashtags = hashtags[mask]
    users = users[mask]
    # create edges list users -> hashtags
    edges = [(user,hashtag) for user,hashtag_list in zip(users,hashtags) for hashtag in hashtag_list]
    return edges

def remove_emoji(text):
    return EMOJI_PATTERN.sub(r'', text)

def cleanTweetText(text):
    if not isinstance(text, str):
        return ""

    text = URL_PATTERN.sub(" ", text)
    text = MENTION_PATTERN.sub(" ", text)
    text = DIGIT_PATTERN.sub(" ", text)
    text = HTML_PATTERN.sub(" ", text)
    text = remove_emoji(text)
    text = HASHTAG_PATTERN.sub(" ", text)
    if text.startswith("RT"):
        text = text[2:]
    return text

def _doc_to_ngrams(doc, ngram_range, stop_words):
    tokens = []
    for token in doc:
        lemma = token.lemma_.lower()
        if token.is_punct or token.is_space or lemma in stop_words or len(lemma) <= 2:
            continue
        tokens.append(lemma)

    ngrams = []
    for n in range(ngram_range[0], ngram_range[1] + 1):
        ngrams.extend([" ".join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)])
    return ngrams

def tokenizeTweets(texts, ngram_range=(1, 2), batch_size=256):
    cleaned_texts = [cleanTweetText(text) for text in texts]
    nlp, stop_words = _word_resources()
    docs = nlp.pipe(cleaned_texts, batch_size=batch_size)
    return [
        _doc_to_ngrams(doc, ngram_range, stop_words)
        for doc in tqdm(docs, total=len(cleaned_texts), desc="Tokenizing text...")
    ]

def obtainBipartiteEdgesWords(df,removeRetweets=True,removeQuotes=False,removeReplies=False, ngramSize = 1, batch_size=256):
    if "text" not in df or "tweet_type" not in df or "user_id" not in df:
        return []
    # drop all rows with missing text
    df = df.dropna(subset=["text"])
    if(removeRetweets):
        df = df[df["tweet_type"] != "retweet"]
    if(removeQuotes):
        df = df[df["tweet_type"] != "quote"]
    if(removeReplies):
        df = df[df["tweet_type"] != "reply"]

    # convert url strings that looks like lists to actual lists
    users = df["user_id"]
    textData = df["text"]

    if("data_translatedContentText" in df and not df["data_translatedContentText"].isna().all()):
        textData = df["data_translatedContentText"].copy()
        # for the nans, use the original text
        mask = textData.isna()
        textData.loc[mask] = df["text"][mask]

    tokens = pd.Series(
        tokenizeTweets(textData.tolist(), ngram_range=(1,ngramSize), batch_size=batch_size),
        index=textData.index,
    )
    # keep only non-empty lists
    mask = tokens.apply(lambda x: len(x) > 0)
    tokens = tokens[mask]
    users = users[mask]
    # create edges list users -> hashtags
    edges = [(user,token) for user,token_list in zip(users,tokens) for token in token_list]
    return edges

def filterNodes(bipartiteEdges, minRightDegree=1, minRightStrength=1, minLeftDegree=1, minLeftStrength=1):
    # Process right nodes
    if minRightDegree > 1 or minRightStrength > 1:
        uniqueEdges = set(bipartiteEdges)
        rightDegrees = Counter(rightNode for _, rightNode in uniqueEdges)
        rightStrengths = Counter(rightNode for _, rightNode in bipartiteEdges)
        rightNodesToKeep = set(rightDegrees.keys())
        if minRightDegree > 1:
            rightNodesToKeep &= {node for node, degree in rightDegrees.items() if degree >= minRightDegree}
        if minRightStrength > 1:
            rightNodesToKeep &= {node for node, strength in rightStrengths.items() if strength >= minRightStrength}
        bipartiteEdges = [edge for edge in bipartiteEdges if edge[1] in rightNodesToKeep]
    
    # Process left nodes
    if minLeftDegree > 1 or minLeftStrength > 1:
        uniqueEdges = set(bipartiteEdges)
        leftDegrees = Counter(leftNode for leftNode, _ in uniqueEdges)
        leftStrengths = Counter(leftNode for leftNode, _ in bipartiteEdges)
        leftNodesToKeep = set(leftDegrees.keys())
        if minLeftDegree > 1:
            leftNodesToKeep &= {node for node, degree in leftDegrees.items() if degree >= minLeftDegree}
        if minLeftStrength > 1:
            leftNodesToKeep &= {node for node, strength in leftStrengths.items() if strength >= minLeftStrength}
        bipartiteEdges = [edge for edge in bipartiteEdges if edge[0] in leftNodesToKeep]

    return bipartiteEdges
