"""Shared settings for every stage. Spark is tuned for a small single-machine run."""
import os

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, 'data')
OUT_DIR = os.path.join(BASE, 'outputs')
RAW_CSV = os.path.join(DATA_DIR, 'online_retail_ii.csv')
RAW_PARQUET = os.path.join(DATA_DIR, 'raw_parquet')
CLEAN_PARQUET = os.path.join(DATA_DIR, 'clean_parquet')

# Explicit schema: never let Spark infer types on a 1M-row file (it reads the file twice and
# can turn Quantity/Price into strings if one bad value appears).
RAW_SCHEMA = ("Invoice STRING, StockCode STRING, Description STRING, Quantity INT, "
              "InvoiceDate TIMESTAMP, Price DOUBLE, CustomerID INT, Country STRING")


def get_spark(app_name="OnlineRetailII"):
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder
             .appName(app_name)
             .master("local[1]")                      # one core on this machine
             .config("spark.driver.memory", "1100m")
             .config("spark.sql.shuffle.partitions", "4")
             .config("spark.driver.host", "127.0.0.1")
             .config("spark.ui.enabled", "false")
             .config("spark.sql.parquet.compression.codec", "snappy")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def read_raw(spark):
    return spark.read.csv(RAW_CSV, header=True, schema=RAW_SCHEMA)


def write_report(name, text):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    with open(path, 'w') as fh:
        fh.write(text if text.endswith('\n') else text + '\n')
    return path


def fmt_table(header, rows):
    """Plain aligned text table, so results are readable in a terminal or a txt file."""
    rows = [[('' if c is None else str(c)) for c in r] for r in rows]
    widths = [max([len(str(header[i]))] + [len(r[i]) for r in rows]) for i in range(len(header))]
    out = ['  '.join(str(header[i]).ljust(widths[i]) for i in range(len(header))),
           '  '.join('-' * widths[i] for i in range(len(header)))]
    out += ['  '.join(r[i].ljust(widths[i]) for i in range(len(header))) for r in rows]
    return '\n'.join(out)


def dump(rows, cols=None):
    """collect() a Spark DataFrame into (header, rows) for fmt_table."""
    rows = rows.collect() if hasattr(rows, 'collect') else rows
    header = cols or (rows[0].__fields__ if rows else [])
    return header, [list(r) for r in rows]
