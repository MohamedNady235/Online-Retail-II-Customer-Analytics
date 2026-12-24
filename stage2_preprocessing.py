"""
STAGE 2 - Data preprocessing and cleaning
=========================================
Missing values, duplicates, cancellations, returns, non-product codes and the
derived columns the later stages need.

Every filter is applied one at a time and counted, so the report shows a
cleaning funnel: how many rows (and how much money) each rule removes.
The cleaned table is written to data/clean_parquet, which stages 3-7 read.

Run:  python stage2_preprocessing.py
"""
import os
from common import (get_spark, read_raw, write_report, fmt_table,
                    RAW_PARQUET, CLEAN_PARQUET)
from pyspark.sql import functions as F


def build_clean(spark, force=False):
    """Return the cleaned DataFrame, building the parquet copy if it is missing."""
    if os.path.exists(CLEAN_PARQUET) and not force:
        return spark.read.parquet(CLEAN_PARQUET), None

    raw = (spark.read.parquet(RAW_PARQUET) if os.path.exists(RAW_PARQUET) else read_raw(spark))

    # Revenue has to exist before the funnel so we can report money lost per step.
    cur = raw.withColumn('Revenue', F.col('Quantity') * F.col('Price'))

    def count(df):
        r = df.agg(F.count(F.lit(1)).alias('n'),
                   F.sum('Revenue').alias('rev')).first()
        return r['n'], float(r['rev'] or 0.0)

    steps = [
        ("raw file", lambda d: d),
        ("drop exact duplicate rows", lambda d: d.dropDuplicates()),
        ("drop rows with missing CustomerID", lambda d: d.filter(F.col('CustomerID').isNotNull())),
        ("drop rows with missing Description", lambda d: d.filter(F.col('Description').isNotNull())),
        ("drop cancelled invoices (Invoice starts with C)", lambda d: d.filter(~F.col('Invoice').startswith('C'))),
        ("drop non-positive Quantity (returns/errors)", lambda d: d.filter(F.col('Quantity') > 0)),
        ("drop non-positive Price (free/error lines)", lambda d: d.filter(F.col('Price') > 0)),
        ("keep only real product codes", lambda d: d.filter(F.col('StockCode').rlike('^[0-9]{5}[A-Za-z]?$'))),
    ]

    funnel = []
    prev_n, prev_rev = count(cur)
    funnel.append(("raw file", prev_n, prev_n, 0, prev_rev, prev_rev))
    for name, fn in steps[1:]:
        cur = fn(cur)
        n, rev = count(cur)
        funnel.append((name, prev_n, n, prev_n - n, prev_rev, rev))
        prev_n, prev_rev = n, rev

    # ---- derived columns used by every later stage -----------------------
    clean = (cur
             .withColumn('Description', F.upper(F.trim(F.col('Description'))))
             .withColumn('Year', F.year('InvoiceDate'))
             .withColumn('Month', F.month('InvoiceDate'))
             .withColumn('DayOfWeek', F.date_format('InvoiceDate', 'EEE'))
             .withColumn('Hour', F.hour('InvoiceDate'))
             .withColumn('Revenue', F.round(F.col('Revenue'), 2))
             .cache())

    clean.write.mode('overwrite').parquet(CLEAN_PARQUET)
    return spark.read.parquet(CLEAN_PARQUET), funnel


def main():
    spark = get_spark("Stage2-Preprocessing")
    clean, funnel = build_clean(spark, force=True)

    rows = clean.count()
    kpi = clean.agg(F.sum('Revenue').alias('revenue'),
                    F.countDistinct('Invoice').alias('orders'),
                    F.countDistinct('CustomerID').alias('customers'),
                    F.countDistinct('StockCode').alias('products')).first()

    lines = ["STAGE 2 - PREPROCESSING AND CLEANING", "=" * 78, ""]
    lines.append("Why each rule exists:")
    lines.append("  duplicates            the same line can be exported twice; it would double-count revenue")
    lines.append("  missing CustomerID    no customer to analyse or model, so it cannot join the RFM table")
    lines.append("  missing Description   product cannot be named in any result")
    lines.append("  invoices starting 'C' cancellations: the sale was reversed, the money never stayed")
    lines.append("  Quantity <= 0         returns and stock corrections, not sales")
    lines.append("  Price <= 0            free items, manual adjustments and write-offs")
    lines.append("  non-product StockCode POST, M, D, BANK CHARGES, AMAZONFEE, TEST... are not products")
    lines.append("")
    lines.append("CLEANING FUNNEL")
    lines.append(fmt_table(
        ["step", "rows before", "rows after", "dropped", "% dropped", "revenue after (GBP)"],
        [[name, f"{a:,}", f"{b:,}", f"{c:,}", f"{(100.0 * c / a) if a else 0:.2f}%", f"{rev:,.0f}"]
         for (name, a, b, c, _rev_a, rev) in funnel]))
    lines.append("")
    lines.append("Rows removed in total : {:,} of {:,} ({:.2f}%)".format(
        funnel[0][1] - rows, funnel[0][1], 100.0 * (funnel[0][1] - rows) / funnel[0][1]))
    lines.append("Revenue removed total : GBP {:,.0f} of {:,.0f} kept".format(
        funnel[0][4] - kpi['revenue'], kpi['revenue']))
    lines.append("")
    lines.append("CLEAN TABLE")
    lines.append(f"rows = {rows:,}   revenue = GBP {kpi['revenue']:,.2f}   orders = {kpi['orders']:,}   "
                 f"customers = {kpi['customers']:,}   products = {kpi['products']:,}")
    lines.append(f"average order value = GBP {kpi['revenue'] / kpi['orders']:,.2f}")
    lines.append("")
    lines.append("OUTPUT SCHEMA (data/clean_parquet)")
    lines.append(fmt_table(["column", "type"], [(f.name, f.dataType.simpleString()) for f in clean.schema.fields]))

    text = '\n'.join(lines)
    print(text)
    print("\nreport ->", write_report("stage2_preprocessing.txt", text))
    spark.stop()


if __name__ == '__main__':
    main()
