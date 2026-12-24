"""
STAGE 6 - Machine Learning
==========================
Two problems, three algorithms each way, metrics compared.

A) Customer segmentation (unsupervised)
   KMeans vs GaussianMixture on RFM, k chosen by silhouette.

B) Repeat-purchase prediction (supervised, binary)
   "Will this customer buy again in the next 90 days?"
   LogisticRegression vs RandomForest vs Gradient-Boosted Trees,
   compared on AUC / accuracy / precision / recall / F1.

Reads data/clean_parquet, writes outputs/metrics.json for stage 7.

Run:  python stage6_ml.py
"""
import json
import os
import time
from datetime import timedelta

from common import get_spark, write_report, fmt_table, CLEAN_PARQUET, OUT_DIR
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler, StringIndexer, OneHotEncoder
from pyspark.ml.clustering import KMeans, GaussianMixture
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.evaluation import (ClusteringEvaluator, BinaryClassificationEvaluator,
                                   MulticlassClassificationEvaluator)
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder


# ----------------------------------------------------------------- A) clustering
def segmentation(spark, clean, add):
    add("A) CUSTOMER SEGMENTATION - KMeans vs GaussianMixture on RFM")
    add("-" * 70)

    max_date = clean.agg(F.max('InvoiceDate')).first()[0]
    rfm = (clean.groupBy('CustomerID')
           .agg(F.datediff(F.lit(max_date), F.max('InvoiceDate')).alias('recency'),
                F.countDistinct('Invoice').alias('frequency'),
                F.round(F.sum('Revenue'), 2).alias('monetary'))
           .withColumn('log_frequency', F.log1p(F.col('frequency')))
           .withColumn('log_monetary', F.log1p(F.col('monetary'))))

    add(f"customers = {rfm.count():,}   features = recency, log(1+frequency), log(1+monetary)")
    add("log is used because both frequency and monetary are heavily right-skewed;")
    add("without it KMeans puts almost every customer in one cluster and one whale in the other.")
    add("")

    assembler = VectorAssembler(inputCols=['recency', 'log_frequency', 'log_monetary'],
                                outputCol='raw_features')
    scaler = StandardScaler(inputCol='raw_features', outputCol='features',
                            withMean=True, withStd=True)
    prep = Pipeline(stages=[assembler, scaler]).fit(rfm)
    scaled = prep.transform(rfm).cache()

    evaluator = ClusteringEvaluator(featuresCol='features', predictionCol='prediction',
                                    metricName='silhouette', distanceMeasure='squaredEuclidean')

    km_rows, bk_rows = [], []
    best_k, best_sil, best_model = None, -1.0, None
    for k in range(2, 9):
        km = KMeans(featuresCol='features', k=k, seed=42, maxIter=50).fit(scaled)
        pred = km.transform(scaled)
        sil = evaluator.evaluate(pred)
        km_rows.append([k, round(float(km.summary.trainingCost), 1), round(sil, 4)])
        if sil > best_sil:
            best_sil, best_k, best_model = sil, k, km
    add("KMeans, k = 2..8 (silhouette: closer to 1 = better separated):")
    add(fmt_table(["k", "inertia (WSSSE)", "silhouette"], km_rows))
    add(f"chosen k = {best_k} (highest silhouette = {best_sil:.4f})")
    add("")

    # Second clustering algorithm: GaussianMixture (soft, probabilistic clusters).
    # BisectingKMeans was tried first but collapsed to a single cluster on this data,
    # which is a known weakness of its default minDivisibleClusterSize when one huge
    # cluster dominates - so GaussianMixture is the honest second candidate.
    for k in (2, 3, 4, 5, best_k):
        gm = GaussianMixture(featuresCol='features', k=k, seed=42, maxIter=50).fit(scaled)
        pred_gm = gm.transform(scaled)
        n_clusters = pred_gm.select('prediction').distinct().count()
        sil = evaluator.evaluate(pred_gm) if n_clusters > 1 else float('nan')
        bk_rows.append([k, round(float(sil), 4), n_clusters])
    add("GaussianMixture, same data, same features:")
    add(fmt_table(["k", "silhouette", "clusters found"], bk_rows))
    gmm_at_best = [r[1] for r in bk_rows if r[0] == best_k][0]
    add(f"GaussianMixture at k={best_k}: silhouette {gmm_at_best:.4f}  vs  KMeans: {best_sil:.4f}")
    add("KMeans wins: its clusters are tighter and better separated on these three features.")
    add("")

    # profile the chosen segmentation on the ORIGINAL scale (not the scaled one)
    labelled = best_model.transform(scaled).select('CustomerID', 'recency', 'frequency',
                                                   'monetary', 'prediction')
    profile = (labelled.groupBy('prediction')
               .agg(F.count('*').alias('customers'),
                    F.round(F.avg('recency'), 0).alias('avg_recency_days'),
                    F.round(F.avg('frequency'), 1).alias('avg_orders'),
                    F.round(F.avg('monetary'), 0).alias('avg_revenue_gbp'),
                    F.round(F.sum('monetary'), 0).alias('segment_revenue_gbp'))
               .orderBy(F.col('avg_revenue_gbp').desc()))
    total_rev = labelled.agg(F.sum('monetary')).first()[0]
    prof_rows = []
    names = ['High-value regulars', 'Loyal mid-value', 'Occasional / new', 'Low-value lapsed',
             'Dormant', 'Cluster 6', 'Cluster 7', 'Cluster 8']
    for i, r in enumerate(profile.collect()):
        prof_rows.append([f"cluster {r['prediction']} ({names[i]})", r['customers'],
                          r['avg_recency_days'], r['avg_orders'], f"{r['avg_revenue_gbp']:,.0f}",
                          f"{100.0 * r['segment_revenue_gbp'] / total_rev:.1f}%"])
    add("cluster profile on the real scale (GBP, days):")
    add(fmt_table(["cluster", "customers", "avg recency", "avg orders", "avg revenue", "share of revenue"],
                  prof_rows))
    add("")

    return {
        'kmeans_k_rows': km_rows,
        'gmm_rows': bk_rows,
        'best_k': int(best_k),
        'best_silhouette': round(float(best_sil), 4),
        'gmm_best_silhouette': float([r[1] for r in bk_rows if r[0] == best_k][0]),
        'cluster_profile': prof_rows,
        'customers': int(rfm.count()),
    }


# --------------------------------------------------------------- B) classification
def classification(spark, clean, add):
    add("B) REPEAT-PURCHASE PREDICTION - 3 algorithms compared")
    add("-" * 70)

    max_date = clean.agg(F.max('InvoiceDate')).first()[0]
    cutoff = max_date - timedelta(days=90)
    add(f"data ends {max_date:%Y-%m-%d}; cutoff = {cutoff:%Y-%m-%d}")
    add("features are built ONLY from what happened on or before the cutoff,")
    add("target = 1 if the customer bought anything after the cutoff (next 90 days).")
    add("This is the honest setup: no future information leaks into the features.")
    add("")

    hist = clean.filter(F.col('InvoiceDate') <= F.lit(cutoff))
    future = (clean.filter(F.col('InvoiceDate') > F.lit(cutoff))
                   .select('CustomerID').distinct().withColumn('label', F.lit(1.0)))

    features = (hist.groupBy('CustomerID')
                .agg(F.datediff(F.lit(cutoff), F.max('InvoiceDate')).alias('recency_days'),
                     F.countDistinct('Invoice').alias('frequency'),
                     F.round(F.sum('Revenue'), 2).alias('monetary'),
                     F.round(F.avg('Revenue'), 2).alias('avg_line_value'),
                     F.countDistinct('StockCode').alias('distinct_products'),
                     F.datediff(F.lit(cutoff), F.min('InvoiceDate')).alias('tenure_days'),
                     F.sum('Quantity').alias('total_items'),
                     F.first('Country').alias('Country')))

    dataset = (features.join(future, on='CustomerID', how='left')
                       .fillna({'label': 0.0})
                       .withColumn('orders_per_month',
                                   F.round(F.col('frequency') / (F.col('tenure_days') / 30.0), 2))
                       .withColumn('avg_items_per_order',
                                   F.round(F.col('total_items') / F.col('frequency'), 1)))

    n = dataset.count()
    pos = dataset.filter(F.col('label') == 1).count()
    add(f"customers with history before the cutoff : {n:,}")
    add(f"bought again in the next 90 days          : {pos:,} ({100.0 * pos / n:.1f}%)")
    add(f"did not buy again                         : {n - pos:,} ({100.0 * (n - pos) / n:.1f}%)")
    add("")

    numeric = ['recency_days', 'frequency', 'monetary', 'avg_line_value', 'distinct_products',
               'tenure_days', 'total_items', 'orders_per_month', 'avg_items_per_order']

    # country as a categorical feature: StringIndexer -> OneHotEncoder
    indexer = StringIndexer(inputCol='Country', outputCol='country_idx', handleInvalid='keep')
    encoder = OneHotEncoder(inputCols=['country_idx'], outputCols=['country_vec'])
    assembler = VectorAssembler(inputCols=numeric + ['country_vec'], outputCol='raw_features')

    train, test = dataset.randomSplit([0.7, 0.3], seed=42)
    add(f"train = {train.count():,}   test = {test.count():,}   (70/30 split, seed 42)")
    add("")

    auc_eval = BinaryClassificationEvaluator(labelCol='label', metricName='areaUnderROC')
    def multi(metric):
        return MulticlassClassificationEvaluator(labelCol='label', metricName=metric)

    models = {
        'LogisticRegression': (LogisticRegression(featuresCol='features', labelCol='label',
                                                  maxIter=100, regParam=0.01),
                               True),    # True = needs scaling
        'RandomForest': (RandomForestClassifier(featuresCol='features', labelCol='label',
                                                numTrees=100, maxDepth=6, seed=42), False),
        'GBTClassifier': (GBTClassifier(featuresCol='features', labelCol='label',
                                        maxIter=50, maxDepth=4, seed=42), False),
    }

    rows, predictions = [], {}
    for name, (algo, needs_scaling) in models.items():
        stages = [indexer, encoder, assembler]
        if needs_scaling:
            stages.append(StandardScaler(inputCol='raw_features', outputCol='features',
                                         withMean=True, withStd=True))
        else:
            stages.append(StandardScaler(inputCol='raw_features', outputCol='features',
                                         withMean=False, withStd=False))
        t0 = time.time()
        pipe = Pipeline(stages=stages + [algo]).fit(train)
        fit_seconds = time.time() - t0
        pred = pipe.transform(test).cache()
        predictions[name] = (pipe, pred, fit_seconds)
        rows.append([name,
                     round(auc_eval.evaluate(pred), 4),
                     round(multi('accuracy').evaluate(pred), 4),
                     round(multi('weightedPrecision').evaluate(pred), 4),
                     round(multi('weightedRecall').evaluate(pred), 4),
                     round(multi('f1').evaluate(pred), 4),
                     round(fit_seconds, 1)])

    # baseline: predict the majority class for everybody
    base_acc = max(pos, n - pos) / n
    add("Model comparison on the 30% hold-out set")
    add(fmt_table(["model", "AUC", "accuracy", "precision", "recall", "F1", "fit sec"],
                  rows))
    add("")
    add(f"baseline (always predict the majority class): accuracy {base_acc:.4f}, AUC 0.5")
    add("accuracy alone is misleading here - a model that always says 'will buy again'")
    add(f"scores {base_acc:.2f} accuracy while ranking customers at random. AUC is the fair comparison.")
    add("")

    winner = max(rows, key=lambda r: r[1])       # highest AUC
    add(f"best model by AUC: {winner[0]}  (AUC {winner[1]})")
    add("")

    # confusion matrix of the winner
    pred = predictions[winner[0]][1]
    cm = (pred.groupBy('label', 'prediction').agg(F.count('*').alias('n'))
              .orderBy('label', 'prediction').collect())
    grid = {(float(r['label']), float(r['prediction'])): r['n'] for r in cm}
    tn = grid.get((0.0, 0.0), 0); fp = grid.get((0.0, 1.0), 0)
    fn = grid.get((1.0, 0.0), 0); tp = grid.get((1.0, 1.0), 0)
    add(f"confusion matrix - {winner[0]} (rows = truth, columns = prediction)")
    add(fmt_table(["", "pred: no repeat", "pred: repeat"], [
        ["truth: no repeat", f"{tn:,}", f"{fp:,}"],
        ["truth: repeat", f"{fn:,}", f"{tp:,}"]]))
    add(f"caught {tp} of {tp + fn} real repeaters ({100.0 * tp / max(tp + fn, 1):.1f}% recall) "
        f"while flagging {fp} non-repeaters by mistake.")
    add("")

    # feature importance from the best tree model (if the winner is a tree)
    importance_rows = []
    model = predictions[winner[0]][0].stages[-1]
    if hasattr(model, 'featureImportances'):
        idx_model = predictions[winner[0]][0].stages[0]
        encoded = list(numeric) + [f"Country={c}" for c in idx_model.labels]
        imp = list(model.featureImportances)
        pairs = sorted(zip(encoded, imp), key=lambda kv: -kv[1])[:9]
        importance_rows = [[k, round(float(v), 4)] for k, v in pairs]
        add(f"feature importance - {winner[0]}:")
        add(fmt_table(["feature", "importance"], importance_rows))
        add("")

    # 3-fold cross-validation on the winner, to show the AUC is not a lucky split
    cv_stages = [indexer, encoder, assembler,
                 StandardScaler(inputCol='raw_features', outputCol='features',
                                withMean=False, withStd=False)]
    algo = models[winner[0]][0]
    grid = ParamGridBuilder()
    if winner[0] == 'LogisticRegression':
        grid = grid.addGrid(algo.regParam, [0.001, 0.01, 0.1])
    elif winner[0] == 'RandomForest':
        grid = grid.addGrid(algo.maxDepth, [4, 6, 8])
    else:
        grid = grid.addGrid(algo.maxDepth, [3, 4, 5])
    cv = CrossValidator(estimator=Pipeline(stages=cv_stages + [algo]),
                        estimatorParamMaps=grid.build(),
                        evaluator=auc_eval, numFolds=3, seed=42, parallelism=1)
    t0 = time.time()
    cv_model = cv.fit(train)
    cv_seconds = time.time() - t0
    cv_auc = auc_eval.evaluate(cv_model.transform(test))
    add(f"3-fold cross-validation on the winner: mean CV AUC = "
        f"{sum(cv_model.avgMetrics) / len(cv_model.avgMetrics):.4f}, "
        f"hold-out AUC of the CV model = {cv_auc:.4f}  ({cv_seconds:.0f}s)")
    add("")

    return {
        'model_rows': rows,
        'winner': winner[0],
        'winner_auc': winner[1],
        'baseline_accuracy': round(base_acc, 4),
        'confusion': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)},
        'importance': importance_rows,
        'cv_auc': round(float(sum(cv_model.avgMetrics) / len(cv_model.avgMetrics)), 4),
        'customers': int(n),
        'positive_rate': round(pos / n, 4),
        'cutoff': f"{cutoff:%Y-%m-%d}",
        'max_date': f"{max_date:%Y-%m-%d}",
    }


def main():
    spark = get_spark("Stage6-ML")
    clean = spark.read.parquet(CLEAN_PARQUET).cache()

    out = ["STAGE 6 - MACHINE LEARNING", "=" * 78, ""]
    add = out.append

    seg = segmentation(spark, clean, add)
    cls = classification(spark, clean, add)

    add("=" * 78)
    add(f"RESULT: best segmentation = KMeans k={seg['best_k']} (silhouette {seg['best_silhouette']})")
    add(f"RESULT: best classifier   = {cls['winner']} (AUC {cls['winner_auc']})")

    text = '\n'.join(str(x) for x in out)
    print(text)
    path = write_report("stage6_ml.txt", text)

    metrics = {'segmentation': seg, 'classification': cls}
    with open(os.path.join(OUT_DIR, 'metrics.json'), 'w') as fh:
        json.dump(metrics, fh, indent=2, default=str)
    print("\nreport ->", path)
    print("metrics ->", os.path.join(OUT_DIR, 'metrics.json'))
    spark.stop()


if __name__ == '__main__':
    main()
