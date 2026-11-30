# Replicate the CoordinationZ analysis

## Figures

Install `coordinationz[figures]` and run `python reproduction/figures/make_all.py` from the repository root. Pass figure identifiers to render a subset, for example `python reproduction/figures/make_all.py 4 7 S3`. The script creates PDF, SVG, and PNG previews. Ghostscript is optional and adds outlined PDFs. Install Liberation Sans and Liberation Mono to match the figure layout.

| Figure | Script | Input |
| --- | --- | --- |
| 1. Method overview | `fig_overview.py` | Toy examples |
| 2. Data, indicators, and filters | `fig_data.py` | Dataset count and survivor summaries |
| 3. Bipartite and similarity networks | `fig_similarity.py` | Toy examples |
| 4. Activity-conditioned similarity | `fig_nullmodel.py` | Anonymous null summaries and Cuba histograms |
| 5. Indicator and account aggregation | `fig_aggregation.py` | Toy examples and ranking rules |
| 6. Performance of the eight variants | `fig_variants.py` | Aggregate ROC AUC, AP, and precision at 100 |
| 7. Dataset-level performance | `fig_dataset_auc_main.py` | Per-dataset ROC AUC |
| 8. Threshold sensitivity | `fig_auc_thresholds.py` | Per-dataset ROC AUC at three cutoffs |
| Supplementary ROC AUC and AP heatmaps | `fig_supp.py` | Per-dataset ROC AUC and AP |

The scripts live in `reproduction/figures/`. The inputs in `reproduction/inputs/` are small aggregate summaries, with no account identifiers. They reproduce the values and plot structure of the supplied eight-figure revision. The snapshots derive from the saved June 2026 100,000-realization runs and the October evaluation. Request the original data through [Labeled Datasets for Research on Information Operations](https://doi.org/10.5281/zenodo.14141549).

## From the Seçkin–Pote dataset to the figures

Request the campaign files through the paper's Zenodo deposit, then keep the downloads outside the repository. The campaign table there has links for each release, including both Cuba parts. The stem for each of the nine campaigns in the CoordinationZ analysis is in the benchmark mapping. [Dataset paper](https://arxiv.org/abs/2411.10609) · [Zenodo deposit and campaign links](https://zenodo.org/records/14189193) · [Benchmark mapping](../reproduction/inputs/benchmark_mapping.csv)

After copying `config_paper.toml` to `config.local.toml` and updating its paths, run one command per campaign. Replace the example paths with the files obtained from Zenodo.

```bash
python reproduction/run_campaign.py cuba_082020_tweets -c config.local.toml \
  --input /path/to/cuba-part1.csv.gz /path/to/cuba-part2.csv.gz \
  --include-coword --save-occurrences
```

For CSV you can pass plain, gzip-compressed, or single-file ZIP inputs. Parquet requires `python -m pip install 'coordinationz[benchmark]'`. List files for the same campaign in source order. Omit `--include-coword` if you only need the main three-indicator rankings. Install the optional co-word resources described below before using that flag. Only Cuba needs `--save-occurrences` for Figure 4.

Once the rankings are available, generate the figure inputs and redraw:

```bash
python reproduction/evaluate_null_aggregations.py
python reproduction/prepare_figure_data.py --prefix cuba_082020_tweets_paper_nocoword
COORDINATIONZ_FIGURE_INPUTS=reproduction/results python reproduction/figures/make_all.py
```

The evaluation command expects both configurations and the standard data and output paths. The benchmark schema makes ID and label fields available, including `accountid`, `postid`, and `is_control`. The adapter preserves IDs as strings, turns reposts and replies into the indicator pipeline's event types, and parses lists of hashtags and hashed URLs. The deposit schema does not distinguish quotes. These exported fields can yield different results from the authors' original inputs.

## Run individual stages

1. Copy `config_paper.toml` to `config.local.toml` and set its paths. The original benchmark loader expects trusted gzip-compressed Pandas pickle files at `IO_DATASETS/{io,control}/DATASET_{io,control}.pkl.gz` or `IO_DATASETS/{io,control}/DATASET.pkl.gz`. In these files, the loader accepts either `mentions` or `user_mentions` and either `created_at` or `tweet_time`. It normalizes available timestamps to UTC. The file stems used in the saved analysis are mapped to benchmark names in [benchmark_mapping.csv](../reproduction/inputs/benchmark_mapping.csv). If you already have a normalized CSV, put it in `PREPROCESSED_DATASETS`. Its columns include `user_id`, `tweet_type`, `linked_tweet`, `urls`, `hashtags`, `mentioned_users`, and optionally `category` and `text`. Keep IDs as strings and encode lists as Python or JSON string lists.
2. Normalize the benchmark and generate the three indicator networks:

   ```bash
   python pipeline/preprocess/preprocessIO.py DATASET -c config.local.toml
   python pipeline/indicators.py DATASET -c config.local.toml -s paper_nocoword
   ```

   For an anonymized campaign CSV from the benchmark deposit, use `python pipeline/preprocess/preprocessIO.py DATASET --input CAMPAIGN.csv.gz -c config.local.toml`. For Parquet, install `coordinationz[benchmark]` and pass the corresponding file. This adapter uses the fields available in the deposit. In particular, the published schema does not identify quotes separately.

   The activity threshold is ten per account. Co-retweet counts retweets, co-URL counts posts with URLs, and co-hashtag counts posts with at least two hashtags. Co-hashtag and co-URL remove retweets before constructing edges. The bipartite filters retain items with at least ten distinct accounts, then accounts with at least ten remaining distinct items, in one pass.
3. Aggregate the saved networks. Use the configured network and table paths if they differ from the defaults:

   ```bash
   python pipeline/aggregate_indicator_variants.py \
     --input-template 'Outputs/Networks/DATASET_paper_nocoword_{indicator}.xnet' \
     --indicators coretweet cohashtag courl \
     --nodes-csv Outputs/Tables/DATASET_paper_nocoword_filter_survivor_nodes.csv \
     --name DATASET_nocoword --no-visual-xnet
   ```

   The production configuration uses 100 shuffled IDF realizations, two representatives per activity count, 100,000 sampled realizations, seed 9999, and 64 requested workers. Use a small synthetic dataset with lower filter thresholds and fewer draws for a smoke run. Python hash randomization and input ordering can change the account/item index mapping, so pin both when comparing repeated simulations. Account-level products are ranked in log space. Degree and eigenvector variants keep edges with combined values strictly below their respective thresholds.

## Evaluate and redraw

The paper evaluates the accounts that pass the filters for at least one of co-retweet, co-hashtag, and co-URL. It uses nine benchmark datasets, ROC AUC, average precision, and precision at 100. Accounts with conflicting labels are excluded from evaluation. The rank cutoff allocates ties by fractional expectation.

To rerun the evaluation with the saved outputs, point `COORDINATIONZ_DATA_ROOT` at the directory containing `Data/Preprocessed/` and `Outputs/Tables/`, and run `python reproduction/evaluate_null_aggregations.py`. The saved-output evaluation reads both three- and four-indicator summaries for the supplementary comparisons. To generate a matching four-indicator run, install `coordinationz[coword]`, run `python -m spacy download en_core_web_lg` and `python -m nltk.downloader stopwords`, then repeat the indicator command with `-s paper_all4 -i coretweet cohashtag courl coword`. Aggregate it using the four network names and the matching survivor CSV, with `--name DATASET_all4`.

Evaluation writes to `reproduction/results/` by default. Keep the resulting `accounts/` directory local. Run `python reproduction/prepare_figure_data.py` for the historical Cuba Figure 4 data, or pass `--prefix cuba_082020_tweets_paper_nocoword` with newly generated files. The script reads the corresponding filtered co-hashtag occurrence checkpoint. Use `--save-occurrences` on the indicators command to create it. Then point `COORDINATIONZ_FIGURE_INPUTS` at `reproduction/results/` to redraw using those results. Set `COORDINATIONZ_FIGURE_DIR` to change the render destination.

For implementation checks, run `python -m pytest -q`. Run `python reproduction/check_null_model.py --exact-only` to compare the C sampler against exact enumeration in both sampling regimes and verify results across thread counts. Omit `--exact-only` to also run the synthetic calibration and planted-group checks.
