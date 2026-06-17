"""Generate ablation comparison charts (simplified, no Chinese fonts)."""
import json, sys, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(r'D:\Claud Code\yolov11')
INPUT = ROOT / 'results' / 'ablation' / 'ablation_results.json'
OUT_DIR = ROOT / 'results' / 'ablation'

plt.rcParams['axes.unicode_minus'] = False

with open(INPUT, 'r', encoding='utf-8') as f:
    raw = json.load(f)

def recalc(result):
    pcm = result['per_class_metrics']
    valid = {k: v for k, v in pcm.items() if v.get('Targets', 0) > 0}
    om = result['overall_metrics']
    def avg(key):
        vals = [v[key] for v in valid.values() if key in v]
        return sum(vals) / len(vals) if vals else 0
    return {
        'name': result['ablation_name'],
        'mAP@0.5': avg('AP@0.5'),
        'mAP@0.75': avg('AP@0.75'),
        'mAP@0.5:0.95': avg('AP@0.5:0.95'),
        'Precision': avg('Precision'),
        'Recall': avg('Recall'),
        'F1': avg('F1'),
        'FPS': om.get('FPS', 0),
        'mAP@0.5_orig': om.get('mAP@0.5', 0),
        'mAP@0.75_orig': om.get('mAP@0.75', 0),
        'mAP@0.5:0.95_orig': om.get('mAP@0.5:0.95', 0),
        'Precision_orig': om.get('Precision', 0),
        'Recall_orig': om.get('Recall', 0),
        'F1_orig': om.get('F1', 0),
        'history': result['training_history'],
    }

data = [recalc(r) for r in raw]
short = ['Baseline\n(EffNet-B2)', '+CBAM', '+Swin', '+CBAM\n+Swin', 'Full\n(+Loss)']
x = np.arange(len(data))
w = 0.22
BG = '#fafafa'
C = ['#2ecc71', '#3498db', '#e67e22', '#9b59b6', '#e74c3c']

def style(ax, title):
    ax.set_facecolor(BG)
    ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8)

# === Figure 1: 2x2 overview ===
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.patch.set_facecolor('white')

# (1) mAP
ax = axes[0, 0]
style(ax, 'mAP Comparison (25 valid classes)')
v1 = [d['mAP@0.5'] for d in data]
v2 = [d['mAP@0.75'] for d in data]
v3 = [d['mAP@0.5:0.95'] for d in data]
b1 = ax.bar(x - w, v1, w, label='mAP@0.5', color='#2ecc71', edgecolor='white', lw=0.5)
b2 = ax.bar(x, v2, w, label='mAP@0.75', color='#3498db', edgecolor='white', lw=0.5)
b3 = ax.bar(x + w, v3, w, label='mAP@0.5:0.95', color='#e67e22', edgecolor='white', lw=0.5)
for bars in [b1, b2, b3]:
    for bar in bars:
        h = bar.get_height()
        if h > 0.01:
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.008, f'{h:.3f}', ha='center', va='bottom', fontsize=6.5)
ax.legend(fontsize=8, loc='upper left')
ax.set_ylim(0, 1.0)
ax.set_ylabel('mAP')

# (2) P/R/F1
ax = axes[0, 1]
style(ax, 'Precision / Recall / F1')
v1 = [d['Precision'] for d in data]
v2 = [d['Recall'] for d in data]
v3 = [d['F1'] for d in data]
b1 = ax.bar(x - w, v1, w, label='Precision', color='#2ecc71', edgecolor='white', lw=0.5)
b2 = ax.bar(x, v2, w, label='Recall', color='#3498db', edgecolor='white', lw=0.5)
b3 = ax.bar(x + w, v3, w, label='F1', color='#e67e22', edgecolor='white', lw=0.5)
for bars in [b1, b2, b3]:
    for bar in bars:
        h = bar.get_height()
        if h > 0.001:
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.008, f'{h:.4f}', ha='center', va='bottom', fontsize=6)
ax.legend(fontsize=8, loc='upper right')
ax.set_ylim(0, 1.1)

# (3) Val Loss curves
ax = axes[1, 0]
style(ax, 'Training Curves (Val Loss)')
for i, d in enumerate(data):
    hist = d['history']
    ep = [h['epoch'] for h in hist]
    vl = [h['val_loss'] for h in hist]
    ax.plot(ep, vl, color=C[i], linewidth=1.8, label=short[i].replace('\n', ' '), marker='.', markersize=3)
ax.legend(fontsize=7, loc='upper right')
ax.set_xlabel('Epoch')
ax.set_ylabel('Val Loss')

# (4) FPS
ax = axes[1, 1]
style(ax, 'Inference Speed (FPS)')
fps = [d['FPS'] for d in data]
bars = ax.bar(x, fps, 0.5, color=C, edgecolor='white', lw=0.5)
for bar, val in zip(bars, fps):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.15, f'{val:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
ax.set_ylabel('FPS')
ax.set_ylim(0, max(fps) * 1.25)

fig.suptitle('Ablation Study - Cleaned Metrics (25 valid classes, 22 removed)', fontsize=14, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(str(OUT_DIR / 'ablation_summary_cleaned.png'), dpi=180, bbox_inches='tight')
plt.close(fig)
print('Saved: ablation_summary_cleaned.png')

# === Figure 2: Original vs Cleaned mAP ===
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.patch.set_facecolor('white')
pairs = [
    ('mAP@0.5', 'mAP@0.5_orig', 'mAP@0.5'),
    ('mAP@0.75', 'mAP@0.75_orig', 'mAP@0.75'),
    ('mAP@0.5:0.95', 'mAP@0.5:0.95_orig', 'mAP@0.5:0.95'),
]
for idx, (title_k, orig_k, new_k) in enumerate(pairs):
    ax = axes[idx]
    style(ax, f'{title_k}: Original vs Cleaned')
    ov = [d[orig_k] for d in data]
    nv = [d[new_k] for d in data]
    b1 = ax.bar(x - 0.18, ov, 0.36, label='Original (47 cls)', color='#bdc3c7', edgecolor='white', lw=0.5)
    b2 = ax.bar(x + 0.18, nv, 0.36, label='Cleaned (25 cls)', color='#2ecc71', edgecolor='white', lw=0.5)
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            if h > 0.01:
                ax.text(bar.get_x() + bar.get_width()/2, h + 0.006, f'{h:.3f}', ha='center', va='bottom', fontsize=6.5)
    ax.legend(fontsize=7)
    ax.set_ylim(0, 1.0)
fig.suptitle('Impact of Removing Invalid Classes (Targets=0)', fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
fig.savefig(str(OUT_DIR / 'ablation_original_vs_cleaned.png'), dpi=180, bbox_inches='tight')
plt.close(fig)
print('Saved: ablation_original_vs_cleaned.png')

# === Figure 3: Trend line chart ===
fig, ax = plt.subplots(figsize=(10, 6))
fig.patch.set_facecolor('white')
lines = [
    ('mAP@0.5', 'mAP@0.5', '#2ecc71'),
    ('mAP@0.75', 'mAP@0.75', '#3498db'),
    ('mAP@0.5:0.95', 'mAP@0.5:0.95', '#e67e22'),
]
for label, key, color in lines:
    vals = [d[key] for d in data]
    ax.plot(x, vals, 'o-', color=color, linewidth=2, markersize=8, label=label)
    for i, v in enumerate(vals):
        ax.annotate(f'{v:.4f}', (i, v), textcoords='offset points', xytext=(0, 10), ha='center', fontsize=8, fontweight='bold')
best_map50 = max(d['mAP@0.5'] for d in data)
best_i = [d['mAP@0.5'] for d in data].index(best_map50)
ax.plot(best_i, best_map50, '*', color='#e74c3c', markersize=18, zorder=5)
ax.annotate(f'Best = {best_map50:.4f}', xy=(best_i, best_map50), xytext=(3.2, 0.88),
            fontsize=9, color='#e74c3c', fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=1.5),
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#fff3cd', edgecolor='#e74c3c'))
ax.set_xticks(x)
ax.set_xticklabels(short, fontsize=9)
ax.set_ylabel('Score', fontsize=11)
ax.set_title('Cleaned Metrics Trend Across Ablation Configs', fontsize=13, fontweight='bold')
ax.legend(fontsize=10, loc='lower right')
ax.set_ylim(0.4, 0.92)
ax.grid(alpha=0.3, linestyle='--')
ax.set_facecolor(BG)
plt.tight_layout()
fig.savefig(str(OUT_DIR / 'ablation_trend_cleaned.png'), dpi=180, bbox_inches='tight')
plt.close(fig)
print('Saved: ablation_trend_cleaned.png')

# === Figure 4: Summary table ===
fig, ax = plt.subplots(figsize=(14, 3.5))
fig.patch.set_facecolor('white')
ax.axis('off')
cols = ['Config', 'mAP@0.5\n(25cls)', 'mAP@0.75\n(25cls)', 'mAP@0.5:0.95\n(25cls)',
        'Precision', 'Recall', 'F1', 'FPS', 'mAP@0.5\n(47cls)', 'mAP@0.5:0.95\n(47cls)']
rows = []
for d in data:
    rows.append([
        d['name'],
        f"{d['mAP@0.5']:.4f}", f"{d['mAP@0.75']:.4f}", f"{d['mAP@0.5:0.95']:.4f}",
        f"{d['Precision']:.4f}", f"{d['Recall']:.4f}", f"{d['F1']:.4f}", f"{d['FPS']:.1f}",
        f"{d['mAP@0.5_orig']:.4f}", f"{d['mAP@0.5:0.95_orig']:.4f}",
    ])
table = ax.table(cellText=rows, colLabels=cols, loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.6)
for j in range(len(cols)):
    table[0, j].set_facecolor('#2c3e50')
    table[0, j].set_text_props(color='white', fontweight='bold')
for i in range(len(rows)):
    bg = '#ecf0f1' if i % 2 == 0 else 'white'
    for j in range(len(cols)):
        table[i+1, j].set_facecolor(bg)
best_i = np.argmax([d['mAP@0.5'] for d in data])
for j in range(1, 8):
    table[best_i+1, j].set_facecolor('#d5f5e3')
    table[best_i+1, j].set_text_props(fontweight='bold')
ax.set_title('Ablation Study Summary (25 valid classes | 22 Targets=0 classes removed)',
             fontsize=12, fontweight='bold', pad=20)
fig.savefig(str(OUT_DIR / 'ablation_summary_table.png'), dpi=180, bbox_inches='tight')
plt.close(fig)
print('Saved: ablation_summary_table.png')
print('\nAll 4 charts generated successfully.')
