"""
STAGE 5 - Spark SQL
===================
Register the clean table as a temporary view and answer the business questions
in SQL: KPIs, country ranking, monthly trend, best products, RFM segments,
repeat-purchase behaviour, shopping hours.

Reads data/clean_parquet.

Run:  python stage5_spark_sql.py
"""
import os
from common import get_spark, write_report, fmt_table, CLEAN_PARQUET, OUT_DIR
from pyspark.sql import functions as F


def main():
    spark = get_spark("Stage5-SparkSQL")
    clean = spark.read.parquet(CLEAN_PARQUET).cache()
    clean.createOrReplaceTempView('retail')          # temporary view, dies with the session
    out = []
    add = out.append

    add("STAGE 5 - SPARK SQL")
    add("=" * 78)
    add("temporary view: retail  (same rows as the DataFrame, queryable with SQL)")
    add("")

    queries = []

    queries.append(("Q1  Business KPIs for the whole period", """
        SELECT ROUND(SUM(Revenue), 2)              AS total_revenue_gbp,
               COUNT(DISTINCT Invoice)             AS orders,
               COUNT(DISTINCT CustomerID)          AS customers,
               COUNT(DISTINCT StockCode)           AS products,
               ROUND(SUM(Revenue) / COUNT(DISTINCT Invoice), 2) AS avg_order_value,
               ROUND(SUM(Quantity) / COUNT(DISTINCT Invoice), 1) AS items_per_order
        FROM retail
    """))

    queries.append(("Q2  Top 10 countries by revenue, with share of total", """
        WITH totals AS (SELECT SUM(Revenue) AS grand_total FROM retail),
             by_country AS (
                SELECT Country,
                       ROUND(SUM(Revenue), 2)          AS revenue,
                       COUNT(DISTINCT CustomerID)      AS customers,
                       COUNT(DISTINCT Invoice)         AS orders
                FROM retail GROUP BY Country)
        SELECT b.Country, b.revenue,
               ROUND(100.0 * b.revenue / t.grand_total, 2) AS pct_of_total,
               b.customers, b.orders,
               ROUND(b.revenue / b.orders, 2)              AS avg_order_value
        FROM by_country b CROSS JOIN totals t
        ORDER BY b.revenue DESC
        LIMIT 10
    """))

    queries.append(("Q3  Monthly revenue with month-over-month growth", """
        WITH monthly AS (
            SELECT Year, Month, ROUND(SUM(Revenue), 2) AS revenue
            FROM retail GROUP BY Year, Month)
        SELECT Year, Month, revenue,
               LAG(revenue) OVER (ORDER BY Year, Month)                    AS prev_month,
               ROUND(100.0 * (revenue - LAG(revenue) OVER (ORDER BY Year, Month))
                     / LAG(revenue) OVER (ORDER BY Year, Month), 1)        AS mom_pct
        FROM monthly
        ORDER BY Year, Month
    """))

    queries.append(("Q4  Top 10 products by revenue", """
        SELECT StockCode, MAX(Description)            AS description,
               ROUND(SUM(Revenue), 2)                 AS revenue,
               SUM(Quantity)                          AS units,
               COUNT(DISTINCT Invoice)                AS orders
        FROM retail
        GROUP BY StockCode
        ORDER BY revenue DESC
        LIMIT 10
    """))

    queries.append(("Q5  RFM segmentation of every customer", """
        WITH per_customer AS (
            SELECT CustomerID,
                   DATEDIFF((SELECT MAX(InvoiceDate) FROM retail), MAX(InvoiceDate)) AS recency_days,
                   COUNT(DISTINCT Invoice)   AS frequency,
                   ROUND(SUM(Revenue), 2)    AS monetary
            FROM retail
            GROUP BY CustomerID),
        scored AS (
            SELECT *,
                   NTILE(5) OVER (ORDER BY recency_days DESC) AS r_score,   -- 5 = bought most recently
                   NTILE(5) OVER (ORDER BY frequency)         AS f_score,
                   NTILE(5) OVER (ORDER BY monetary)          AS m_score
            FROM per_customer)
        SELECT CASE
                 WHEN r_score >= 4 AND f_score >= 4 THEN 'Champions'
                 WHEN r_score >= 3 AND f_score >= 3 THEN 'Loyal'
                 WHEN r_score >= 4 AND f_score <= 2 THEN 'New / promising'
                 WHEN r_score <= 2 AND f_score >= 3 THEN 'At risk (was loyal)'
                 WHEN r_score <= 2 AND f_score <= 2 THEN 'Lost'
                 ELSE 'Occasional'
               END                          AS segment,
               COUNT(*)                     AS customers,
               ROUND(AVG(recency_days), 0)  AS avg_recency_days,
               ROUND(AVG(frequency), 1)     AS avg_orders,
               ROUND(AVG(monetary), 0)      AS avg_revenue_gbp,
               ROUND(SUM(monetary), 0)      AS segment_revenue_gbp
        FROM scored
        GROUP BY segment
        ORDER BY segment_revenue_gbp DESC
    """))

    queries.append(("Q6  Repeat customers: how much of the revenue is repeat business", """
        WITH per_customer AS (
            SELECT CustomerID, COUNT(DISTINCT Invoice) AS orders, SUM(Revenue) AS revenue
            FROM retail GROUP BY CustomerID)
        SELECT CASE WHEN orders = 1 THEN 'one-time buyer' ELSE 'repeat buyer' END AS customer_type,
               COUNT(*)                     AS customers,
               ROUND(SUM(revenue), 0)       AS revenue_gbp,
               ROUND(AVG(orders), 1)        AS avg_orders
        FROM per_customer
        GROUP BY customer_type
    """))

    queries.append(("Q7  When do customers shop (orders by weekday and hour)", """
        SELECT DayOfWeek,
               COUNT(DISTINCT Invoice) AS orders,
               ROUND(SUM(Revenue), 0)  AS revenue_gbp
        FROM retail
        GROUP BY DayOfWeek
        ORDER BY orders DESC
    """))

    for title, sql in queries:
        add(title)
        add("-" * len(title))
        df = spark.sql(sql)
        header = df.columns
        rows = df.collect()
        add(fmt_table(header, [[('' if v is None else v) for v in r] for r in rows]))
        add("")

        # keep the two tables the charts need
        if title.startswith('Q3'):
            df.coalesce(1).write.mode('overwrite').option('header', True).csv(
                os.path.join(OUT_DIR, 'monthly_revenue_csv'))
        if title.startswith('Q2'):
            df.coalesce(1).write.mode('overwrite').option('header', True).csv(
                os.path.join(OUT_DIR, 'top_countries_csv'))

    add("Q8  Check the view is a real table object, not a file copy")
    add(f"   spark.catalog.listTables() -> {[t.name for t in spark.catalog.listTables()]}")
    add("   a temporary view lives in the session's catalog only; it disappears when Spark stops.")

    text = '\n'.join(str(x) for x in out)
    print(text)
    print("\nreport ->", write_report("stage5_spark_sql.txt", text))
    spark.stop()


if __name__ == '__main__':
    main()
