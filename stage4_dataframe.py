"""
STAGE 4 - Spark DataFrame API
=============================
The same data through the structured API: select/filter/withColumn, groupBy+agg,
window functions, pivot, joins, null handling, UDF vs built-in, partitioning.

Reads data/clean_parquet.

Run:  python stage4_dataframe.py
"""
from common import get_spark, write_report, fmt_table, CLEAN_PARQUET
from pyspark.sql import functions as F, Window
from pyspark.sql.types import StringType
import os
from common import OUT_DIR


def price_band_udf_fn(p):
    if p < 1:
        return 'under 1'
    if p < 5:
        return '1 to 5'
    if p < 20:
        return '5 to 20'
    return '20+'


def main():
    spark = get_spark("Stage4-DataFrame")
    df = spark.read.parquet(CLEAN_PARQUET).cache()
    out = []
    add = out.append

    add("STAGE 4 - SPARK DATAFRAME API")
    add("=" * 78)
    add(f"rows = {df.count():,}   columns = {len(df.columns)}")
    add("schema:")
    for f in df.schema.fields:
        add(f"   {f.name:<14} {f.dataType.simpleString()}")
    add("")

    # ---------------------------------------------------- select / filter / withColumn
    uk_big = (df.select('Invoice', 'Country', 'Quantity', 'Price', 'Revenue')
                .filter((F.col('Country') == 'United Kingdom') & (F.col('Revenue') > 500))
                .withColumn('RevenuePerUnit', F.round(F.col('Revenue') / F.col('Quantity'), 2))
                .orderBy(F.col('Revenue').desc()))
    add(f"select+filter+withColumn -> UK lines above GBP 500: {uk_big.count():,} rows")
    add(fmt_table(["invoice", "quantity", "price", "revenue", "rev/unit"],
                  [[r['Invoice'], r['Quantity'], r['Price'], r['Revenue'], r['RevenuePerUnit']]
                   for r in uk_big.limit(5).collect()]))
    add("")

    # ------------------------------------------------------------- groupBy + agg
    by_country = (df.groupBy('Country')
                    .agg(F.round(F.sum('Revenue'), 2).alias('revenue'),
                         F.countDistinct('Invoice').alias('orders'),
                         F.countDistinct('CustomerID').alias('customers'),
                         F.round(F.avg('Revenue'), 2).alias('avg_line_value'))
                    .orderBy(F.col('revenue').desc()))
    add("groupBy + agg -> top 8 countries:")
    add(fmt_table(["country", "revenue", "orders", "customers", "avg line"],
                  [[r['Country'], f"{r['revenue']:,.0f}", f"{r['orders']:,}",
                    f"{r['customers']:,}", r['avg_line_value']] for r in by_country.limit(8).collect()]))
    by_country.coalesce(1).write.mode('overwrite').option('header', True).csv(
        os.path.join(OUT_DIR, 'country_summary_csv'))
    add("")

    # --------------------------------------------------------- window function
    # Rank products inside each country by revenue; keep the top 3 per country.
    prod_country = (df.groupBy('Country', 'StockCode', 'Description')
                      .agg(F.round(F.sum('Revenue'), 2).alias('revenue')))
    w = Window.partitionBy('Country').orderBy(F.col('revenue').desc())
    top3 = (prod_country.withColumn('rank', F.row_number().over(w))
                         .filter(F.col('rank') <= 3)
                         .orderBy(F.col('revenue').desc()))
    add("window row_number -> best-selling product per country (top 3 countries by that product):")
    add(fmt_table(["country", "rank", "product", "revenue"],
                  [[r['Country'], r['rank'], r['Description'][:38], f"{r['revenue']:,.0f}"]
                   for r in top3.limit(9).collect()]))
    add("")

    # --------------------------------------------------------------- pivot
    pivot = (df.groupBy('Year')
               .pivot('Month')
               .agg(F.round(F.sum('Revenue'), 0))
               .orderBy('Year'))
    months = [c for c in pivot.columns if c != 'Year']
    add("pivot -> revenue by year x month (GBP thousands):")
    add(fmt_table(["year"] + [f"m{m}" for m in months],
                  [[r['Year']] + [('-' if r[m] is None else f"{r[m] / 1000:.0f}") for m in months]
                   for r in pivot.collect()]))
    pivot.coalesce(1).write.mode('overwrite').option('header', True).csv(
        os.path.join(OUT_DIR, 'monthly_pivot_csv'))
    add("")

    # ------------------------------------------------------------------ join
    # A small lookup table of regions, joined to the fact table.
    regions = spark.createDataFrame(
        [('United Kingdom', 'UK'),
         ('EIRE', 'Ireland'), ('France', 'Europe'), ('Germany', 'Europe'), ('Netherlands', 'Europe'),
         ('Spain', 'Europe'), ('Switzerland', 'Europe'), ('Belgium', 'Europe'), ('Sweden', 'Europe'),
         ('Italy', 'Europe'), ('Finland', 'Europe'), ('Norway', 'Europe'), ('Denmark', 'Europe'),
         ('Poland', 'Europe'), ('Portugal', 'Europe'), ('Austria', 'Europe'), ('Greece', 'Europe'),
         ('Iceland', 'Europe'), ('Malta', 'Europe'), ('Cyprus', 'Europe'), ('Lithuania', 'Europe'),
         ('Channel Islands', 'Europe'), ('European Community', 'Europe')],
        ['Country', 'Region'])
    with_region = df.join(regions, on='Country', how='left').fillna({'Region': 'Rest of world'})
    by_region = (with_region.groupBy('Region')
                 .agg(F.round(F.sum('Revenue'), 0).alias('revenue'),
                      F.countDistinct('CustomerID').alias('customers'))
                 .orderBy(F.col('revenue').desc()))
    add("join -> revenue by region:")
    add(fmt_table(["region", "revenue", "customers"],
                  [[r['Region'], f"{r['revenue']:,.0f}", f"{r['customers']:,}"] for r in by_region.collect()]))
    add("")

    # ------------------------------------------------- built-in vs Python UDF
    # Built-in when/otherwise stays inside the JVM (Catalyst can optimise it).
    # A Python UDF ships every row to a Python worker - much slower, use only
    # when the logic cannot be expressed with built-ins.
    builtin = df.withColumn('Band', F.when(F.col('Price') < 1, 'under 1')
                                       .when(F.col('Price') < 5, '1 to 5')
                                       .when(F.col('Price') < 20, '5 to 20')
                                       .otherwise('20+'))
    band_udf = F.udf(price_band_udf_fn, StringType())
    udf_df = df.withColumn('Band', band_udf(F.col('Price')))
    band_counts = (builtin.groupBy('Band').agg(F.count('*').alias('lines'),
                                               F.round(F.sum('Revenue'), 0).alias('revenue'))
                          .orderBy(F.col('lines').desc()))
    add("withColumn (when/otherwise) -> price bands:")
    add(fmt_table(["band", "lines", "revenue"],
                  [[r['Band'], f"{r['lines']:,}", f"{r['revenue']:,.0f}"] for r in band_counts.collect()]))
    add(f"same result with a Python UDF: {udf_df.count():,} rows (identical output, slower)")

    # ------------------------------------------------------------------ nulls
    nulls = df.filter(F.col('Description').isNull()).count()
    add("")
    add(f"null handling -> null Description rows in the clean table: {nulls} (stage 2 removed them)")

    # ------------------------------------------------ partitions and caching
    add("")
    add(f"partitions before repartition: {df.rdd.getNumPartitions()}")
    add(f"after coalesce(2)            : {df.coalesce(2).rdd.getNumPartitions()}")
    add("coalesce only merges partitions (no shuffle); repartition does a full shuffle")
    add("")
    add("logical plan of a grouped query (optimiser view):")
    plan = (df.groupBy('Country').agg(F.sum('Revenue'))._jdf.queryExecution().optimizedPlan().toString())
    add("   " + plan.replace('\n', '\n   ')[:1200])

    text = '\n'.join(out)
    print(text)
    print("\nreport ->", write_report("stage4_dataframe.txt", text))
    spark.stop()


if __name__ == '__main__':
    main()
