"""
STAGE 1 - Dataset selection and validation
==========================================
Dataset: Online Retail II (UCI Machine Learning Repository, id 502).
One UK online gift retailer, every transaction from 2009-12-01 to 2011-12-09,
two years in two Excel sheets, converted to one CSV by step0_convert.py.

Why this dataset: it is a real transactional table (~1.07M rows, 8 columns),
which is what the course asks for, and it supports both the analytical stages
(RDD / DataFrame / SQL) and the modelling stage (customer segmentation and
repeat-purchase prediction).

Run:  python stage1_dataset_selection.py
"""
import os
from common import (get_spark, read_raw, write_report, fmt_table,
                    RAW_CSV, RAW_PARQUET, DATA_DIR)
from pyspark.sql import functions as F


def main():
    spark = get_spark("Stage1-DatasetSelection")
    df = read_raw(spark)

    rows = df.count()
    cols = len(df.columns)

    # ---- volume: three honest measurements -------------------------------
    csv_bytes = os.path.getsize(RAW_CSV)
    # Spark's own estimate of the table size in memory (bytes), from the optimised plan
    est_bytes = df._jdf.queryExecution().optimizedPlan().stats().sizeInBytes()

    # columnar copy (what stages 2-7 actually read): smaller and much faster
    df.write.mode('overwrite').parquet(RAW_PARQUET)
    parquet_bytes = sum(os.path.getsize(os.path.join(RAW_PARQUET, f))
                        for f in os.listdir(RAW_PARQUET) if f.endswith('.parquet'))

    mb = lambda b: round(b / 1e6, 1)

    # ---- shape and time span --------------------------------------------
    span = df.agg(F.min('InvoiceDate').alias('first'), F.max('InvoiceDate').alias('last')).first()
    distinct = df.agg(
        F.countDistinct('Invoice').alias('invoices'),
        F.countDistinct('StockCode').alias('stockcodes'),
        F.countDistinct('CustomerID').alias('customers'),
        F.countDistinct('Country').alias('countries')).first()

    # ---- missing values and duplicates ----------------------------------
    null_row = df.select([F.sum(F.col(c).isNull().cast('int')).alias(c) for c in df.columns]).first()
    dup_rows = rows - df.dropDuplicates().count()

    lines = []
    lines.append("STAGE 1 - DATASET SELECTION")
    lines.append("=" * 78)
    lines.append("Dataset : Online Retail II (UCI ML Repository, id 502)")
    lines.append("Source  : https://archive.ics.uci.edu/dataset/502/online+retail+ii")
    lines.append("Content : all transactions of a UK online gift retailer, 2 years")
    lines.append("")
    lines.append("VOLUME (the course asks for 50-100 MB)")
    lines.append(fmt_table(["measure", "size"], [
        ["CSV on disk (what Spark reads)", f"{mb(csv_bytes)} MB"],
        ["Excel source as downloaded", f"{mb(os.path.getsize(os.path.join(DATA_DIR, 'online_retail_II.xlsx')))} MB"],
        ["Parquet (columnar working copy)", f"{mb(parquet_bytes)} MB"],
        ["Spark estimated in-memory size", f"{mb(est_bytes)} MB"],
    ]))
    lines.append("")
    lines.append(f"SHAPE   rows = {rows:,}   columns = {cols}")
    lines.append(f"SPAN    {span['first']}  ->  {span['last']}")
    lines.append(f"ENTITIES invoices = {distinct['invoices']:,}  products = {distinct['stockcodes']:,}  "
                 f"customers = {distinct['customers']:,}  countries = {distinct['countries']}")
    lines.append("")
    lines.append("SCHEMA")
    lines.append(fmt_table(["column", "type", "meaning"], [
        ["Invoice", "string", "invoice number; starts with 'C' when it is a cancellation"],
        ["StockCode", "string", "product code; also holds non-product codes (POST, M, BANK CHARGES...)"],
        ["Description", "string", "product name"],
        ["Quantity", "int", "units on the line; negative on returns"],
        ["InvoiceDate", "timestamp", "date and time of the transaction"],
        ["Price", "double", "unit price in GBP"],
        ["CustomerID", "int", "customer number; null for guest/unknown customers"],
        ["Country", "string", "country of the customer"],
    ]))
    lines.append("")
    lines.append("DATA QUALITY SNAPSHOT (before cleaning)")
    lines.append(fmt_table(["column", "nulls", "% of rows"], [
        [c, f"{null_row[c]:,}", f"{100.0 * null_row[c] / rows:.2f}%"] for c in df.columns
    ]))
    lines.append("")
    lines.append(f"exact duplicate rows : {dup_rows:,}  ({100.0 * dup_rows / rows:.2f}%)")
    neg_qty = df.filter(F.col('Quantity') < 0).count()
    neg_price = df.filter(F.col('Price') < 0).count()
    zero_price = df.filter(F.col('Price') == 0).count()
    cancels = df.filter(F.col('Invoice').startswith('C')).count()
    lines.append(f"negative Quantity    : {neg_qty:,}")
    lines.append(f"negative Price       : {neg_price:,}")
    lines.append(f"zero Price           : {zero_price:,}")
    lines.append(f"cancelled invoices   : {cancels:,}")
    lines.append("")
    lines.append("FIRST 5 ROWS")
    for r in df.limit(5).collect():
        lines.append("   " + str(tuple(r)))

    text = '\n'.join(lines)
    print(text)
    print("\nreport ->", write_report("stage1_dataset_selection.txt", text))
    spark.stop()


if __name__ == '__main__':
    main()
