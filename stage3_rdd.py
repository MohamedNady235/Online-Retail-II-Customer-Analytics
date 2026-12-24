"""
STAGE 3 - RDD: transformations and actions
==========================================
The same questions answered with the low-level RDD API: map, flatMap, filter,
distinct, reduceByKey, aggregateByKey, sortBy, join  (transformations - lazy)
and count, take, first, reduce, takeOrdered, countByKey, collect (actions - run the job).

Reads data/clean_parquet (built by stage 2).

Run:  python stage3_rdd.py
"""
import time
from common import get_spark, write_report, fmt_table, CLEAN_PARQUET
from pyspark.sql import functions as F


def main():
    spark = get_spark("Stage3-RDD")
    clean = spark.read.parquet(CLEAN_PARQUET)
    out = []
    add = out.append

    add("STAGE 3 - RDD (TRANSFORMATIONS AND ACTIONS)")
    add("=" * 78)

    # ---------------------------------------------------------------- build
    # DataFrame -> RDD: one Python Row per line item. From here nothing is optimised
    # by Catalyst, so the code below is exactly what the cluster executes.
    rdd = clean.rdd
    add(f"partitions                : {rdd.getNumPartitions()}")

    # ACTION count() - triggers a full scan
    add(f"count() rows              : {rdd.count():,}")

    # ACTION first() / take(n)
    add(f"first()                   : {tuple(rdd.first())}")
    add("take(3) - first three line items:")
    for r in rdd.take(3):
        add("   " + str(tuple(r)))

    # ------------------------------------------- TRANSFORMATION map + filter
    # Keep only big wholesale lines (Quantity >= 500) and project 4 fields.
    big = (rdd.filter(lambda r: r['Quantity'] >= 500)
              .map(lambda r: (r['StockCode'], r['Description'], r['Quantity'], r['Country'])))
    add("")
    add("map + filter  -> line items with Quantity >= 500 (take 5):")
    for r in big.take(5):
        add("   " + str(r))

    # ------------------------------------------- map + reduceByKey (revenue)
    # reduceByKey combines locally on each partition before the shuffle
    # (a combiner runs first). groupByKey would shuffle every value instead -
    # that is the classic RDD mistake and the usual viva question.
    country_rev = (clean.select('Country', 'Revenue').rdd
                   .map(lambda r: (r['Country'], r['Revenue']))
                   .reduceByKey(lambda a, b: a + b))

    # ACTION takeOrdered with a key: top 10 countries by revenue
    top_countries = country_rev.takeOrdered(10, key=lambda kv: -kv[1])
    add("")
    add("reduceByKey  -> top 10 countries by revenue (GBP):")
    add(fmt_table(["country", "revenue"],
                  [[c, f"{v:,.2f}"] for c, v in top_countries]))

    # ------------------------------------------------ reduceByKey on products
    prod_qty = (clean.select('StockCode', 'Description', 'Quantity').rdd
                .map(lambda r: ((r['StockCode'], r['Description']), r['Quantity']))
                .reduceByKey(lambda a, b: a + b))
    top_products = prod_qty.takeOrdered(10, key=lambda kv: -kv[1])
    add("")
    add("reduceByKey  -> top 10 products by units sold:")
    add(fmt_table(["code", "product", "units"],
                  [[k[0], k[1][:44], f"{v:,}"] for k, v in top_products]))

    # ---------------------------------------------- distinct + reduceByKey
    # Orders per hour of the day: first deduplicate invoice/hour pairs,
    # otherwise one order with 20 lines would be counted 20 times.
    by_hour = (clean.select('Invoice', 'Hour').rdd
               .distinct()
               .map(lambda r: (r['Hour'], 1))
               .reduceByKey(lambda a, b: a + b)
               .sortByKey())
    add("")
    add("distinct + reduceByKey -> orders by hour of day:")
    add(fmt_table(["hour", "orders"], [[f"{h:02d}:00", f"{c:,}"] for h, c in by_hour.collect()]))

    # ------------------------------------- aggregateByKey: average order value
    # Step 1: total per (country, invoice) -> one value per order
    invoice_total = (clean.select('Invoice', 'Country', 'Revenue').rdd
                     .map(lambda r: ((r['Country'], r['Invoice']), r['Revenue']))
                     .reduceByKey(lambda a, b: a + b))
    # Step 2: aggregateByKey with a zero value, a partition-local function and a merge function
    aov = (invoice_total
           .aggregateByKey((0.0, 0),
                           lambda acc, v: (acc[0] + v, acc[1] + 1),      # within partition
                           lambda a, b: (a[0] + b[0], a[1] + b[1]))       # across partitions
           .mapValues(lambda s: s[0] / s[1]))
    top_aov = sorted([(c, v) for c, v in aov.collect() if v > 0], key=lambda kv: -kv[1])[:5]
    add("")
    add("aggregateByKey -> highest average order value (countries with > 0 revenue):")
    add(fmt_table(["country", "avg order value"],
                  [[c, f"{v:,.2f}"] for c, v in top_aov]))

    # --------------------------------------------------- join two RDDs
    country_orders = invoice_total.map(lambda kv: (kv[0][0], 1)).reduceByKey(lambda a, b: a + b)
    joined = country_rev.join(country_orders)          # (country, (revenue, orders))
    add("")
    add("join(revenue, orders) -> 5 largest markets:")
    add(fmt_table(["country", "revenue", "orders"],
                  [[c, f"{rev:,.0f}", f"{n:,}"] for c, (rev, n) in
                   joined.takeOrdered(5, key=lambda kv: -kv[1][0])]))

    # ------------------------------------------- flatMap + map + reduceByKey
    # Word count on product descriptions - the classic RDD example.
    words = (clean.select('Description').rdd
             .flatMap(lambda r: r['Description'].split())
             .filter(lambda w: len(w) > 3 and w.isalpha())
             .map(lambda w: (w, 1))
             .reduceByKey(lambda a, b: a + b))
    add("")
    add("flatMap word count -> 10 most frequent words in product names:")
    add(fmt_table(["word", "count"], [[w, f"{c:,}"] for w, c in
                                      words.takeOrdered(10, key=lambda kv: -kv[1])]))

    # ------------------------------------------------- ACTION reduce
    # A hand-written sum, to show reduce returns one Python value.
    total = clean.select('Revenue').rdd.map(lambda r: r['Revenue']).reduce(lambda a, b: a + b)
    add("")
    add(f"reduce(sum) revenue      : GBP {total:,.2f}")
    add(f"DataFrame sum(Revenue)   : GBP {clean.agg(F.sum('Revenue')).first()[0]:,.2f}  (same answer)")

    # ------------------------------------------------- ACTION countByKey
    by_country = (clean.select('Country').rdd
                  .map(lambda r: (r['Country'], 1))
                  .countByKey())
    add("")
    add(f"countByKey -> {len(by_country)} countries; United Kingdom = {by_country['United Kingdom']:,} rows "
        f"({100.0 * by_country['United Kingdom'] / sum(by_country.values()):.1f}% of the table)")

    # ------------------------------------------- caching changes the runtime
    # Without persist every action re-reads and re-filters the parquet.
    expensive = clean.select('Country', 'Revenue').rdd.filter(lambda r: r['Revenue'] > 500)
    t0 = time.time(); n1 = expensive.count(); t1 = time.time()
    n2 = expensive.count(); t2 = time.time()
    expensive.persist()
    n3 = expensive.count(); t3 = time.time()
    n4 = expensive.count(); t4 = time.time()
    add("")
    add("CACHE DEMO on filter(Revenue > 500), rows = {:,}".format(n1))
    add(fmt_table(["run", "seconds"], [
        ["1st count (no cache)", f"{t1 - t0:.2f}"],
        ["2nd count (no cache)", f"{t2 - t1:.2f}"],
        ["1st count (persisted)", f"{t3 - t2:.2f}"],
        ["2nd count (persisted)", f"{t4 - t3:.2f}"],
    ]))
    expensive.unpersist()

    add("")
    add("TRANSFORMATIONS used : map, flatMap, filter, distinct, reduceByKey, aggregateByKey, sortBy, join")
    add("ACTIONS used         : count, first, take, takeOrdered, reduce, countByKey, collect")

    text = '\n'.join(out)
    print(text)
    print("\nreport ->", write_report("stage3_rdd.txt", text))
    spark.stop()


if __name__ == '__main__':
    main()
