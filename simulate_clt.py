import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 1. 設定中文字型
font_path_reg = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font_path_bold = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
if os.path.exists(font_path_reg) and os.path.exists(font_path_bold):
    font_manager.fontManager.addfont(font_path_reg)
    font_manager.fontManager.addfont(font_path_bold)
    font_name = font_manager.FontProperties(fname=font_path_reg).get_name()
    plt.rcParams['font.sans-serif'] = [font_name, 'DejaVu Sans']
else:
    plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'PingFang TC', 'Noto Sans CJK TC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 2. 理論參數與模擬設定
mu = 3.5
sigma = np.sqrt(35 / 12)  # ≈ 1.7078
rng = np.random.default_rng(42)
n_groups = 1000
sample_sizes = [1, 5, 30]
colors = ['#4E79A7', '#F28E2B', '#59A14F']

# 3. 產生三組模擬資料與直方圖
fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.5), sharex=True, dpi=200)
fig.patch.set_facecolor('white')
x_grid = np.linspace(0.5, 6.5, 500)

means_dict = {}
stats_summary = []

for ax, n, color in zip(axes, sample_sizes, colors):
    rolls = rng.integers(1, 7, size=(n_groups, n))
    sample_means = rolls.mean(axis=1)
    means_dict[n] = sample_means

    sim_mean = sample_means.mean()
    sim_std = sample_means.std(ddof=1)
    theo_se = sigma / np.sqrt(n)
    stats_summary.append((n, sim_mean, sim_std, theo_se, sample_means.min(), sample_means.max()))

    if n == 1:
        bins = np.arange(0.5, 7.0, 1.0)
    elif n == 5:
        bins = np.arange(0.9, 6.3, 0.2)
    else:
        bins = np.arange(0.5, 6.6, 0.1)

    ax.hist(
        sample_means, bins=bins, density=True, color=color,
        alpha=0.78, edgecolor='white', linewidth=0.8, label='模擬樣本平均數'
    )

    if n == 1:
        ax.hlines(1 / 6, 0.5, 6.5, colors='#2C3E50', linestyles='--', linewidth=1.7, label='理論均勻分配 (1/6)')
    else:
        pdf = (1 / (theo_se * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_grid - mu) / theo_se) ** 2)
        ax.plot(x_grid, pdf, color='#2C3E50', linewidth=2.0, label='理論常態曲線')

    ax.axvline(mu, color='#E15759', linestyle=':', linewidth=1.8, label='理論平均 (3.5)')
    ax.set_title(f'每組擲 {n} 次 (n = {n})', fontsize=13.5, fontweight='bold', pad=10, color='#1F2937')
    ax.set_xlabel('樣本平均數 (Sample Mean)', fontsize=11, color='#374151', labelpad=6)
    ax.set_xlim(0.5, 6.5)
    ax.set_xticks([1, 2, 3, 4, 5, 6])
    ax.grid(axis='y', linestyle='--', alpha=0.35, color='#9CA3AF')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#9CA3AF')
    ax.spines['bottom'].set_color('#9CA3AF')

    info_text = (
        f'模擬平均：{sim_mean:.3f}\n'
        f'模擬標準差：{sim_std:.3f}\n'
        f'理論標準誤：{theo_se:.3f}'
    )
    ax.text(
        0.04, 0.94, info_text, transform=ax.transAxes, va='top', ha='left',
        fontsize=9.5, color='#1F2937',
        bbox=dict(boxstyle='round,pad=0.45', facecolor='#F9FAFB', edgecolor='#D1D5DB', alpha=0.95)
    )
    ax.legend(loc='upper right', fontsize=8.8, frameon=True, facecolor='white', edgecolor='#E5E7EB')

axes[0].set_ylabel('機率密度 (Density)', fontsize=11, color='#374151')
axes[0].set_ylim(0, 0.30)
axes[1].set_ylim(0, 0.72)
axes[2].set_ylim(0, 1.72)

fig.suptitle(
    '擲骰子模擬中央極限定理 (Central Limit Theorem) — 各重複 1,000 組',
    fontsize=15.5, fontweight='bold', y=0.98, color='#111827'
)
plt.tight_layout(rect=[0, 0, 1, 0.92])

# 4. 儲存圖表與 CSV
out_dir = '/working_dir/c_c1c13db9b6cd8b50/artifacts/file_generation/ttl=63d/output'
os.makedirs(out_dir, exist_ok=True)
os.makedirs('figures', exist_ok=True)
fig.savefig(os.path.join(out_dir, 'clt_dice_simulation.png'), dpi=200, bbox_inches='tight', facecolor='white')
plt.close(fig)

csv_path = os.path.join(out_dir, 'clt_dice_simulation.csv')
with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
    writer = csv.writer(f)
    writer.writerow(['group_id', 'mean_n1', 'mean_n5', 'mean_n30'])
    for i in range(n_groups):
        writer.writerow([
            i + 1,
            f'{means_dict[1][i]:.4f}',
            f'{means_dict[5][i]:.4f}',
            f'{means_dict[30][i]:.4f}'
        ])

for n, sm, ss, tse, mn, mx in stats_summary:
    print(f'n={n:2d} | sim_mean={sm:.4f} | sim_std={ss:.4f} | theo_se={tse:.4f} | min={mn:.3f} | max={mx:.3f}')