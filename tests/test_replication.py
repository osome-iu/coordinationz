from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import toml
import xnetwork as xn

from coordinationz import __version__, fastcosine
from coordinationz.nullmodel import bipartiteNullModelSimilarity


ROOT = Path(__file__).resolve().parents[1]


def test_conditional_tail_and_threads():
    edges = np.column_stack((np.repeat(np.arange(4), 2), [0, 0, 0, 1, 1, 2, 2, 3]))
    arguments = {
        "bipartiteIndexedEdges": edges, "weights": None,
        "degreePairs": np.array([[2, 2]]), "groupOrder": np.arange(2),
        "groupOffsets": np.array([0, 2]), "originalSimilarities": np.array([0., .5]),
        "uniqueDegrees": np.array([2]), "realizations": 1000, "seed": 771,
        "showProgress": False,
    }
    one = fastcosine.nullModelPValuesStreaming(**arguments, threads=1)
    four = fastcosine.nullModelPValuesStreaming(**arguments, threads=4)
    assert one["workers_used"] == 1
    assert four["workers_used"] == 4
    np.testing.assert_array_equal(one["null_count"], [1000, 1000])
    np.testing.assert_array_equal(one["pvalues"], four["pvalues"])
    assert one["pvalues"][0] == 1.0
    assert 0 < one["pvalues"][1] < 1


def test_public_api():
    assert __version__ == "0.3.1"
    occurrences = [("a", "x"), ("a", "y"), ("b", "x"), ("b", "y"), ("c", "z")]
    output = bipartiteNullModelSimilarity(
        occurrences, backend="c_streaming", idf="smoothlog", workers=1,
        realizations=30, IDFWeightsRealizations=5, showProgress=False, seed=11,
    )
    assert output["workers_used"] == 1
    assert len(output["indexedEdges"]) == 1
    np.testing.assert_allclose(output["similarities"], [1.0])
    assert 1 / 31 <= output["pvalues"][0] <= 1


def test_indicator_and_aggregation_commands(tmp_path):
    config = toml.load(ROOT / "config_paper.toml")
    config["paths"]["PREPROCESSED_DATASETS"] = "data"
    config["indicator"].update(minUserActivities=1, minUserDegree=1, minItemDegree=1)
    config["nullmodel"].update(realizations=100, IDFWeightsRealizations=5, workers=2, showProgress=False)
    (tmp_path / "data").mkdir()
    with (tmp_path / "config.toml").open("w") as handle:
        toml.dump(config, handle)
    pd.DataFrame({
        "postid": ["1", "2", "3", "4", "5"],
        "accountid": ["01", "01", "02", "02", "03"],
        "post_text": ["one", "repost", "two", "repost", "three"],
        "is_control": [False, False, True, True, True],
        "is_repost": [False, True, False, True, False],
        "in_reply_to_postid": [None] * 5,
        "reposted_postid": [None, "1", None, "1", None],
        "urls": ["[]"] * 5,
        "hashtags": ["['alpha', 'beta']", "[]", "['alpha', 'beta']", "[]", "[]"],
        "account_mentions": ["[]"] * 5,
    }).to_csv(tmp_path / "campaign.csv.gz", index=False)
    subprocess.run([
        sys.executable, str(ROOT / "reproduction/run_campaign.py"), "example",
        "--input", "campaign.csv.gz", "-c", "config.toml", "--save-occurrences",
    ], cwd=tmp_path, check=True)
    for indicator in ("coretweet", "cohashtag"):
        graph = xn.load(tmp_path / f"Outputs/Networks/example_paper_nocoword_{indicator}.xnet")
        assert set(graph.vs["Label"]) == {"01", "02"}
        assert graph.ecount() == 1
        assert graph.es["pvalue"][0] > 0

    assert (tmp_path / "Outputs/Networks/example_paper_nocoword_cohashtag_filtered_bipartite_edges.pkl").is_file()
    empty = xn.load(tmp_path / "Outputs/Networks/example_paper_nocoword_courl.xnet")
    assert empty.vcount() == empty.ecount() == 0
    assert empty.vs["Label"] == []

    summary = pd.read_csv(tmp_path / "Outputs/Tables/example_nocoword_aggregation_variant_auc_summary.csv")
    assert len(summary) == 27
    nodes = pd.read_csv(tmp_path / "Outputs/Tables/example_nocoword_pvalue_ePRODUCT_nPRODUCT_nodes.csv",
                        dtype={"user_id": str})
    assert set(nodes.user_id) == {"01", "02"}


def test_anonymized_benchmark_preprocessing(tmp_path):
    from coordinationz.preprocess_utilities import loadPreprocessedData, preprocessBenchmarkData

    posts = pd.DataFrame({
        "postid": ["01", "02", "03"], "accountid": ["001", "002", "003"],
        "post_text": ["test", "repost", "reply"], "is_repost": [False, True, False],
        "is_control": [True, False, False], "in_reply_to_postid": [None, None, "01"],
        "reposted_postid": [None, "01", None], "hashtags": ["['one', 'two']", "[]", "[]"],
        "urls": ["['hash']", "[]", None], "account_mentions": ["[]", None, "001"],
    })
    first = tmp_path / "anonymized-first.csv.gz"
    second = tmp_path / "anonymized-second.csv.gz"
    posts.iloc[:2].to_csv(first, index=False)
    posts.iloc[2:].to_csv(second, index=False)
    preprocessBenchmarkData([first, second], tmp_path / "sample.csv")
    normalized = loadPreprocessedData(
        "sample", config={"paths": {"PREPROCESSED_DATASETS": tmp_path}}
    )
    assert normalized.user_id.tolist() == ["001", "002", "003"]
    assert normalized.tweet_type.tolist() == ["tweet", "retweet", "reply"]
    assert normalized.linked_tweet.iloc[1:].tolist() == ["01", "01"]
    assert normalized.category.tolist() == ["control", "io", "io"]
    assert normalized.hashtags.tolist() == [["one", "two"], [], []]
