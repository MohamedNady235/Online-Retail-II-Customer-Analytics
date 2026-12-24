# Big Data Project - Online Retail II (PySpark)

Dataset: **Online Retail II**, UCI (id 502) - every transaction of a UK online gift retailer, 2009-12-01 to 2011-12-09.

**Volume:** CSV that Spark reads = **93.2 MB** (inside the required 50-100 MB), 1,067,371 rows, 8 columns.
The original Excel download is 45.6 MB; the columnar Parquet copy is 7.2 MB.

## Results at a glance

| question | answer |
|---|---|
| cleaning | 1,067,371 raw rows -> **775,543** clean rows, GBP 17,011,272 revenue, 5,852 customers |
| who are the customers (SQL RFM) | **Champions: 1,576 customers, GBP 11,885,695 - about 70% of revenue** |
| who are the customers (KMeans) | 2 clusters, **silhouette 0.5991** at k=2 |
| will a customer buy again in 90 days | **GBT, ROC-AUC 0.8643** hold-out, **0.7727** on 3-fold CV |
| honest caveat | the hold-out split is optimistic; 0.77-0.86 is the fair range |

## Repository layout

```
.
├── README.md                     this file
├── requirements.txt              pyspark 3.5.3, pandas, openpyxl, numpy, matplotlib
├── metrics.json                  every number the pipeline produced, machine-readable
├── step0_convert.py              one-off: the two Excel sheets -> one CSV
├── common.py                     shared paths and SparkSession
├── stage1_dataset_selection.py   ... stage7_final_results.py   the seven stages
├── run_all.py                    runs stages 1-7 in order
├── make_charts.py                rebuilds charts/ from the clean data
├── outputs/                      the console output of each stage, committed
├── charts/                       the five figures used in the presentation
└── presentation.pdf              the slide deck
```

The dataset itself is not committed: download **Online Retail II** (UCI, id 502), put the
`.xlsx` in `data/`, and run `step0_convert.py` once. Everything after that is reproducible
from the scripts and is recorded in `outputs/`.

## Files

| stage | file                        | what it does                                                                     |
|-------|-----------------------------|----------------------------------------------------------------------------------|
| 0     | step0_convert.py            | xlsx (2 sheets) -> one CSV, run once                                             |
| 1     | stage1_dataset_selection.py | load, explicit schema, volume, missing values, duplicates                        |
| 2     | stage2_preprocessing.py     | cleaning funnel: duplicates, nulls, cancellations, returns, non-product codes    |
| 3     | stage3_rdd.py               | RDD: map, flatMap, filter, distinct, reduceByKey, aggregateByKey, join + actions |
| 4     | stage4_dataframe.py         | DataFrame: select, groupBy, window, pivot, join, UDF vs built-in                 |
| 5     | stage5_spark_sql.py         | temporary view + 7 SQL queries                                                   |
| 6     | stage6_ml.py                | segmentation (KMeans vs GaussianMixture) and prediction (LR vs RF vs GBT)        |
| 7     | stage7_final_results.py     | final comparison, winner, business numbers                                       |
| -     | run_all.py                  | runs stages 1-7 in order                                                         |
| -     | make_charts.py              | charts for the presentation (charts/*.png)                                       |

```
pip install -r requirements.txt
python step0_convert.py      # once, needs pandas + openpyxl
python run_all.py            # stages 1-7, writes outputs/*.txt
python make_charts.py
```

Every stage also runs alone (`python stage3_rdd.py`); stages 3-7 read `data/clean_parquet`, which stage 2 builds if it is missing.

## Stage 1 - dataset

**Code:** [`stage1_dataset_selection.py`](stage1_dataset_selection.py) &nbsp;·&nbsp; **Output:** [`outputs/stage1_dataset_selection.txt`](outputs/stage1_dataset_selection.txt)

| measure                                     | value                       |
|---------------------------------------------|-----------------------------|
| rows / columns                              | 1,067,371 / 8               |
| invoices / products / customers / countries | 53,628 / 5,305 / 5,942 / 43 |
| period                                      | 2009-12-01 to 2011-12-09    |
| null CustomerID                             | 243,007 (22.8%)             |
| null Description                            | 4,382 (0.4%)                |
| exact duplicate rows                        | 34,335 (3.2%)               |

## Stage 2 - cleaning funnel

**Code:** [`stage2_preprocessing.py`](stage2_preprocessing.py) &nbsp;·&nbsp; **Output:** [`outputs/stage2_preprocessing.txt`](outputs/stage2_preprocessing.txt)

| step                           | rows before | rows after | dropped | revenue after (GBP) |
|--------------------------------|-------------|------------|---------|---------------------|
| raw file                       | 1,067,371   | 1,067,371  | -       | 19,287,251          |
| drop exact duplicates          | 1,067,371   | 1,033,036  | 34,335  | 18,855,534          |
| drop missing CustomerID        | 1,033,036   | 797,885    | 235,151 | 16,289,991          |
| drop missing Description       | 797,885     | 797,885    | 0       | 16,289,991          |
| drop cancelled invoices (C...) | 797,885     | 779,495    | 18,390  | 17,374,804          |
| drop Quantity <= 0             | 779,495     | 779,495    | 0       | 17,374,804          |
| drop Price <= 0                | 779,495     | 779,425    | 70      | 17,374,804          |
| keep real product codes        | 779,425     | 775,543    | 3,882   | 17,011,272          |

Clean table: **775,543 rows, GBP 17,011,272 revenue, 36,593 orders, 5,852 customers, 4,616 products, average order GBP 464.88**.

Two numbers worth explaining in the viva:
- `Quantity <= 0` removes 0 rows: every negative quantity sat on a cancellation invoice (`C...`), which the previous step already removed.
- Revenue *rises* when cancellations are dropped (16.29M -> 17.37M) because a cancellation carries negative revenue.

## Stage 3 - RDD results

**Code:** [`stage3_rdd.py`](stage3_rdd.py) &nbsp;·&nbsp; **Output:** [`outputs/stage3_rdd.txt`](outputs/stage3_rdd.txt)

Top 5 countries by revenue (reduceByKey): UK 14,238,990 / EIRE 583,234 / Netherlands 549,773 / Germany 381,885 / France 307,916.
Top 5 products by units (reduceByKey): WORLD WAR 2 GLIDERS 105,185 / WHITE HANGING HEART T-LIGHT HOLDER 91,757 / PAPER CRAFT LITTLE BIRDIE 80,995 / ASSORTED COLOUR BIRD ORNAMENT 78,234 / MEDIUM CERAMIC TOP STORAGE JAR 77,916.
Busiest hours (distinct invoices): 12:00 6,128 orders, 13:00 5,380, 11:00 4,562, 10:00 4,319, 14:00 4,500.

Caching demo (filter Revenue > 500, 775k rows on one core): the second `count()` on a persisted RDD returns in a fraction of the first - see `outputs/stage3_rdd.txt` for the measured seconds.

## Stage 4 - DataFrame results

**Code:** [`stage4_dataframe.py`](stage4_dataframe.py) &nbsp;·&nbsp; **Output:** [`outputs/stage4_dataframe.txt`](outputs/stage4_dataframe.txt)

Revenue by region (join with a 23-row lookup table): UK 14,238,990 / Europe 1,912,766 / Ireland 583,234.
Pivot year x month shows the Christmas peak every November (2010-11: GBP 1,153,486; 2011-11: 1,135,600).
Window `row_number()` gives the best-selling product per country: REGENCY CAKESTAND 3 TIER leads in EIRE and Germany, WHITE HANGING HEART T-LIGHT HOLDER leads in the UK.

## Stage 5 - SQL results

**Code:** [`stage5_spark_sql.py`](stage5_spark_sql.py) &nbsp;·&nbsp; **Output:** [`outputs/stage5_spark_sql.txt`](outputs/stage5_spark_sql.txt)

| KPI                 | value             |
|---------------------|-------------------|
| total revenue       | GBP 17,011,271.70 |
| orders              | 36,593            |
| customers           | 5,852             |
| products            | 4,616             |
| average order value | GBP 464.88        |
| items per order     | 286.6             |

RFM segmentation in SQL (NTILE(5) scores):

| segment             | customers | avg recency (days) | avg orders | avg revenue | segment revenue |
|---------------------|-----------|--------------------|------------|-------------|-----------------|
| Champions           | 1,576     | 20                 | 14.8       | GBP 7,542   | GBP 11,885,695  |
| Loyal               | 1,222     | 73                 | 5.2        | GBP 2,106   | GBP 2,573,501   |
| At risk (was loyal) | 712       | 358                | 5.5        | GBP 2,140   | GBP 1,523,678   |
| Lost                | 1,630     | 453                | 1.3        | GBP 422     | GBP 687,053     |
| Occasional          | 423       | 107                | 1.4        | GBP 543     | GBP 229,660     |
| New / promising     | 289       | 33                 | 1.2        | GBP 386     | GBP 111,685     |

Repeat buyers: 4,234 customers (72%) produce GBP 16,456,438 of revenue; 1,618 one-time buyers produce GBP 554,834.
Busiest day: Thursday (7,693 orders, GBP 3,677,469).

## Stage 6 - machine learning

**Code:** [`stage6_ml.py`](stage6_ml.py) &nbsp;·&nbsp; **Output:** [`outputs/stage6_ml.txt`](outputs/stage6_ml.txt)

### A) Segmentation - KMeans vs GaussianMixture on RFM (5,852 customers)

| k | KMeans silhouette |
|---|-------------------|
| 2 | 0.5991            |
| 3 | 0.5758            |
| 4 | 0.5279            |
| 5 | 0.5349            |
| 6 | 0.5135            |
| 7 | 0.4958            |
| 8 | 0.4547            |

Chosen: **KMeans, k = 2, silhouette 0.5991**.
GaussianMixture at the same k reaches silhouette 0.4156 - weaker separation on the same three features.
(BisectingKMeans was tried first and collapsed to a single cluster on this data, so it was replaced.)

Silhouette peaks at k = 2 because the data really has two populations: regulars and lapsed one-timers.
If the presentation wants finer segments, k = 4 scores 0.5279 and is still defensible; the six named
segments in the Stage 5 SQL query (Champions, Loyal, At risk...) are the version to show to a business audience.

| cluster                         | customers | avg recency | avg orders | avg revenue | share of revenue |
|---------------------------------|-----------|-------------|------------|-------------|------------------|
| cluster 1 (High-value regulars) | 2680      | 63.0        | 11.5       | 5,744       | 90.5%            |
| cluster 0 (Loyal mid-value)     | 3172      | 315.0       | 1.8        | 510         | 9.5%             |

### B) Repeat purchase in the next 90 days - 3 algorithms

Cutoff 2011-09-10 (data ends 2011-12-09). Features use only data up to the cutoff; target = bought again after it. 5,256 customers, 43.5% positive.

| model              | AUC    | accuracy | precision | recall | F1     | fit seconds |
|--------------------|--------|----------|-----------|--------|--------|-------------|
| LogisticRegression | 0.8194 | 0.744    | 0.7428    | 0.744  | 0.742  | 20.6        |
| RandomForest       | 0.8316 | 0.762    | 0.7652    | 0.762  | 0.7568 | 25.6        |
| GBTClassifier      | 0.8643 | 0.7893   | 0.7908    | 0.7893 | 0.7864 | 23.7        |

Baseline (always predict the majority class): accuracy 0.5645, AUC 0.5.
3-fold cross-validation on the winner: mean AUC 0.7727.
Say both numbers honestly: the hold-out AUC is 0.8643, the cross-validated one is 0.7727.
The gap means the single split was a little optimistic; ~0.77-0.86 is the fair range.

**Winner: GBTClassifier** (AUC 0.8643).

Feature importance:

| feature             | importance |
|---------------------|------------|
| orders_per_month    | 0.1656     |
| recency_days        | 0.1619     |
| distinct_products   | 0.1063     |
| tenure_days         | 0.1044     |
| monetary            | 0.0908     |
| frequency           | 0.0801     |
| total_items         | 0.079      |
| avg_line_value      | 0.0763     |
| avg_items_per_order | 0.0597     |

Confusion matrix of the winner:

|                    | predicted: no repeat | predicted: repeat |
|--------------------|----------------------|-------------------|
| actually no repeat | 743                  | 108               |
| actually repeat    | 208                  | 441               |

## Stage 7 - conclusion

**Code:** [`stage7_final_results.py`](stage7_final_results.py) &nbsp;·&nbsp; **Output:** [`outputs/stage7_final_results.txt`](outputs/stage7_final_results.txt)

- Best classifier: **GBTClassifier**, AUC 0.8643 (cross-validated 0.7727).
- Best segmentation: **KMeans k = 2**, silhouette 0.5991.
- Top segment: cluster 1 (High-value regulars) - 2680 customers holding 90.5% of revenue.
- 72% of customers are repeat buyers and they carry 97% of revenue: retention, not acquisition, is the business case.

## Viva notes (short answers)

**Why Spark and not pandas?** 1.07M rows fits in pandas, but the pipeline is written to scale: the same code runs on a cluster by changing the master. The RDD stage shows the distributed primitives that pandas has no equivalent for.
**Transformation vs action?** Transformations build a lineage graph lazily (map, filter, reduceByKey); actions trigger the job (count, take, collect). Nothing runs until an action.
**reduceByKey vs groupByKey?** reduceByKey combines inside each partition before the shuffle, so much less data moves. groupByKey ships every value and can blow up memory.
**Why cache?** A reused RDD is recomputed from the source on every action; `persist()` keeps it in memory (stage 3 measures the difference).
**Why is CustomerID dropped?** 22.8% of rows have no customer, so they cannot join the RFM table or be modelled. The trade-off is stated in stage 2, with the revenue that leaves with them.
**Why AUC and not accuracy?** The classes are unbalanced; accuracy rewards always predicting the majority class. AUC measures ranking quality across all thresholds.
**Why no leakage?** All features are computed from rows on or before the cutoff date; the target comes from rows strictly after it.
**Why log1p on frequency and monetary?** Both are heavily right-skewed; without the log, KMeans puts nearly every customer in one cluster.

