Console output of each stage, committed so the numbers can be read without running Spark.

| file | stage |
|---|---|
| stage1_dataset_selection.txt | 1 - dataset and missing values |
| stage2_preprocessing.txt | 2 - cleaning funnel |
| stage3_rdd.txt | 3 - RDD results and the cache timing |
| stage4_dataframe.txt | 4 - DataFrame results |
| stage5_spark_sql.txt | 5 - SQL KPIs and RFM segments |
| stage6_ml.txt | 6 - segmentation and the three classifiers |
| stage7_final_results.txt | 7 - comparison, winner, business numbers |

Regenerate with `python run_all.py` from the repository root.
