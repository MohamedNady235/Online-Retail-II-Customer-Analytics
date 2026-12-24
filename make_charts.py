"""Presentation charts from the result files written by stages 4-6.  python make_charts.py"""
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, 'outputs')
CH = os.path.join(BASE, 'charts')
os.makedirs(CH, exist_ok=True)
NAVY = '#14213D'
GOLD = '#C8963E'
SLATE = '#4A5568'


def part_csv(folder):
    files = [f for f in glob.glob(os.path.join(OUT, folder, 'part-*.csv')) if not f.endswith('.crc')]
    return pd.read_csv(files[0])


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(axis='y', color='#E2E8F0', linewidth=0.8)
    ax.set_axisbelow(True)


# 1 - monthly revenue
m = part_csv('monthly_revenue_csv')
m = m.dropna(subset=['revenue']).sort_values(['Year', 'Month'])
m['label'] = m['Year'].astype(int).astype(str) + '-' + m['Month'].astype(int).map('{:02d}'.format)
fig, ax = plt.subplots(figsize=(10, 4.2), dpi=170)
ax.plot(m['label'], m['revenue'] / 1000, color=NAVY, linewidth=2)
ax.fill_between(m['label'], m['revenue'] / 1000, color=NAVY, alpha=0.08)
ax.set_title('Monthly revenue (GBP thousands)', color=NAVY, fontsize=13, loc='left')
ax.set_ylabel('GBP thousands', color=SLATE)
ax.tick_params(axis='x', rotation=90, labelsize=7)
style(ax)
fig.tight_layout()
fig.savefig(os.path.join(CH, '01_monthly_revenue.png'))
plt.close(fig)

# 2 - top countries
c = part_csv('top_countries_csv').head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=170)
ax.barh(c['Country'], c['revenue'] / 1000, color=NAVY)
ax.set_title('Top 10 countries by revenue (GBP thousands)', color=NAVY, fontsize=13, loc='left')
ax.set_xlabel('GBP thousands', color=SLATE)
style(ax)
ax.grid(axis='y', visible=False)
ax.grid(axis='x', color='#E2E8F0', linewidth=0.8)
fig.tight_layout()
fig.savefig(os.path.join(CH, '02_top_countries.png'))
plt.close(fig)

with open(os.path.join(OUT, 'metrics.json')) as fh:
    met = json.load(fh)

# 3 - silhouette vs k
km = pd.DataFrame(met['segmentation']['kmeans_k_rows'], columns=['k', 'inertia', 'silhouette'])
fig, ax = plt.subplots(figsize=(6.5, 4), dpi=170)
ax.plot(km['k'], km['silhouette'], marker='o', color=NAVY, linewidth=2)
best = met['segmentation']['best_k']
ax.scatter([best], [met['segmentation']['best_silhouette']], color=GOLD, s=90, zorder=5,
           label=f'chosen k = {best}')
ax.set_title('KMeans: silhouette by number of clusters', color=NAVY, fontsize=13, loc='left')
ax.set_xlabel('k', color=SLATE)
ax.set_ylabel('silhouette', color=SLATE)
ax.legend(frameon=False, fontsize=8)
style(ax)
fig.tight_layout()
fig.savefig(os.path.join(CH, '03_silhouette.png'))
plt.close(fig)

# 4 - model comparison
mr = pd.DataFrame(met['classification']['model_rows'],
                  columns=['model', 'auc', 'acc', 'prec', 'recall', 'f1', 'sec'])
fig, ax = plt.subplots(figsize=(7, 4), dpi=170)
colors = [GOLD if m_ == met['classification']['winner'] else NAVY for m_ in mr['model']]
bars = ax.bar(mr['model'], mr['auc'], color=colors, width=0.55)
for b, v in zip(bars, mr['auc']):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f'{v:.3f}', ha='center', fontsize=9, color=SLATE)
ax.axhline(0.5, color=SLATE, linestyle='--', linewidth=1)
ax.text(len(mr) - 0.5, 0.51, 'random', fontsize=8, color=SLATE, ha='right')
ax.set_ylim(0, 1)
ax.set_title('Repeat-purchase models: AUC on the hold-out set', color=NAVY, fontsize=13, loc='left')
style(ax)
fig.tight_layout()
fig.savefig(os.path.join(CH, '04_model_auc.png'))
plt.close(fig)

# 5 - cluster revenue share
cp = met['segmentation']['cluster_profile']
labels = [r[0].split(' (')[0] + '\n' + r[0].split(' (')[1].rstrip(')') for r in cp]
shares = [float(r[5].rstrip('%')) for r in cp]
sizes = [int(r[1]) for r in cp]
fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=170)
bars = ax.bar(range(len(cp)), shares, color=[NAVY if i else GOLD for i in range(len(cp))], width=0.6)
ax.set_xticks(range(len(cp)))
ax.set_xticklabels(labels, fontsize=7.5)
for b, s, n in zip(bars, shares, sizes):
    ax.text(b.get_x() + b.get_width() / 2, s + 1, f'{s:.0f}%\n{n:,} cust', ha='center', fontsize=7, color=SLATE)
ax.set_ylabel('share of revenue (%)', color=SLATE)
ax.set_title('Customer segments: who brings the money', color=NAVY, fontsize=13, loc='left')
style(ax)
fig.tight_layout()
fig.savefig(os.path.join(CH, '05_segments.png'))
plt.close(fig)

print('charts written:', sorted(os.listdir(CH)))
