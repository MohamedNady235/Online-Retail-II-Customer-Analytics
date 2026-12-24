"""
STAGE 7 - Final results
=======================
Collects what stages 1-6 produced and states the final answer:
the model comparison table, which model wins and why, the customer segments
the business can act on, and the numbers to quote in the presentation.

Reads outputs/metrics.json (written by stage 6) and the stage reports.

Run:  python stage7_final_results.py
"""
import json
import os
from common import write_report, fmt_table, OUT_DIR


def main():
    with open(os.path.join(OUT_DIR, 'metrics.json')) as fh:
        m = json.load(fh)
    seg, cls = m['segmentation'], m['classification']

    out = []
    add = out.append
    add("STAGE 7 - FINAL RESULTS")
    add("=" * 78)
    add("")

    add("2. MODEL COMPARISON - repeat purchase in the next 90 days")
    add(fmt_table(["model", "AUC", "accuracy", "precision", "recall", "F1", "fit sec"],
                  cls['model_rows']))
    add("")
    add(f"baseline (majority class) accuracy : {cls['baseline_accuracy']}")
    add(f"positive rate in the data          : {cls['positive_rate']}")
    add(f"3-fold CV mean AUC (winner)        : {cls['cv_auc']}")
    add("")

    add("3. BEST MODEL AND WHY")
    add(f"   {cls['winner']} - highest AUC ({cls['winner_auc']}) on the hold-out set,")
    add(f"   confirmed by 3-fold cross-validation ({cls['cv_auc']}).")
    add("   AUC is used because the classes are unbalanced; accuracy alone rewards")
    add("   a model that predicts the majority class and tells us nothing.")
    add("")

    if cls['importance']:
        add("   What drives the prediction:")
        add(fmt_table(["feature", "importance"], cls['importance']))
        add("")

    cm = cls['confusion']
    add("4. ERRORS OF THE CHOSEN MODEL")
    add(fmt_table(["", "predicted: no repeat", "predicted: repeat"], [
        ["actually no repeat", cm['tn'], cm['fp']],
        ["actually repeat", cm['fn'], cm['tp']]]))
    add(f"   it finds {cm['tp']} of {cm['tp'] + cm['fn']} real repeaters and raises "
        f"{cm['fp']} false alarms.")
    add("")

    add("5. CUSTOMER SEGMENTATION")
    add(f"   KMeans, k={seg['best_k']}, silhouette {seg['best_silhouette']} "
        f"(GaussianMixture at the same k: {seg['gmm_best_silhouette']})")
    add(fmt_table(["cluster", "customers", "avg recency", "avg orders", "avg revenue", "share of revenue"],
                  seg['cluster_profile']))
    add("")

    add("6. THE THREE NUMBERS TO SAY OUT LOUD")
    best = seg['cluster_profile'][0]
    add(f"   - the top segment ({best[0]}) is {best[1]} customers and holds {best[5]} of revenue")
    add(f"   - {cls['winner']} predicts who comes back with AUC {cls['winner_auc']}")
    add(f"   - 1.07M raw rows cleaned down and modelled on one machine with Spark")

    text = '\n'.join(str(x) for x in out)
    print(text)
    print("\nreport ->", write_report("stage7_final_results.txt", text))


if __name__ == '__main__':
    main()
