"""STAGE 0 (one-off) - Online Retail II ships as one .xlsx with two sheets.
Spark cannot read .xlsx, so we convert both sheets into one CSV.
Run once:  python step0_convert.py
"""
import glob
import pandas as pd

SRC = glob.glob('/workspace/bigdata/data/*.xlsx')[0]
OUT = '/workspace/bigdata/data/online_retail_ii.csv'

xl = pd.ExcelFile(SRC)
parts = []
for sheet in xl.sheet_names:                      # 'Year 2009-2010' and 'Year 2010-2011'
    df = pd.read_excel(SRC, sheet_name=sheet)
    parts.append(df)

df = pd.concat(parts, ignore_index=True)
df = df.rename(columns={'Customer ID': 'CustomerID'})
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate']).dt.strftime('%Y-%m-%d %H:%M:%S')
df.to_csv(OUT, index=False)
print('rows:', len(df), 'columns:', list(df.columns))
