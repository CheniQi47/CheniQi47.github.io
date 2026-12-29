# =====================================================================
# 任務 B：獨立樣本 t 檢定（q0028_0001 依性別分組）— Python 本機執行版
# 檔案名稱：行統1151_範例問卷資料.csv（僅在本機執行，勿上傳 GitHub/AI）
# =====================================================================

import numpy as np
import pandas as pd
from scipy import stats

FILE_NAME = "行統1151_範例問卷資料.csv"
DV_COL = "q0028_0001"     # 要檢定的題目欄位
MISSING_CODE = 9          # 拒答編碼（轉為遺漏值 NaN）
GROUP_COL = "q0002"       # 性別分組欄位（請確認：若 JASP 中性別是 q0002，請改這裡）

# 1. 讀取本機 CSV（自動嘗試 UTF-8-BOM 與 Big5/CP950 編碼）
try:
    df = pd.read_csv(FILE_NAME, encoding="utf-8-sig")
except UnicodeDecodeError:
    df = pd.read_csv(FILE_NAME, encoding="cp950")

# 2. 自動提示前幾個可能是性別的欄位（只印出代碼次數表，不印個別資料）
print("=== 前幾個欄位代碼次數檢查（確認哪一個只有 1 和 2 代表男/女）===")
for col in ["q0001", "q0002", "q0002b"]:
    if col in df.columns:
        vc = df[col].value_counts(dropna=False).sort_index().to_dict()
        print(f"  {col}: {vc}")

# 如果預設的 GROUP_COL 不是二元代碼，自動檢查其他候選欄位並提醒
if GROUP_COL not in df.columns:
    raise KeyError(f"找不到分組欄位 {GROUP_COL}，請修改程式上方的 GROUP_COL。")

# 3. 遺漏值與變項前處理
print(f"\n=== 處理前 {DV_COL} 次數分配 ===")
print(df[DV_COL].value_counts(dropna=False).sort_index())

df[DV_COL] = pd.to_numeric(df[DV_COL], errors="coerce")
n_refused = int((df[DV_COL] == MISSING_CODE).sum())
df.loc[df[DV_COL] == MISSING_CODE, DV_COL] = np.nan

# 檢查處理後是否有異常數值（例如 98, 99）
unique_dv = sorted(df[DV_COL].dropna().unique().tolist())
print(f"\n=== 處理後 {DV_COL}（已將 {n_refused} 筆拒答 {MISSING_CODE} 設為 NaN）===")
print("剩餘有效數值代碼:", unique_dv)

df[GROUP_COL] = pd.to_numeric(df[GROUP_COL], errors="coerce")
df["sex_label"] = df[GROUP_COL].map({1: "男", 2: "女"})

print(f"\n=== 分組欄位 {GROUP_COL} 轉碼結果（1=男, 2=女）===")
print(df["sex_label"].value_counts(dropna=False))

# 4. 建立完整有效樣本
df_clean = df.dropna(subset=[DV_COL, "sex_label"]).copy()
g1 = df_clean.loc[df_clean["sex_label"] == "男", DV_COL].to_numpy(dtype=float)
g2 = df_clean.loc[df_clean["sex_label"] == "女", DV_COL].to_numpy(dtype=float)
n1, n2 = len(g1), len(g2)

if n1 < 2 or n2 < 2:
    raise ValueError(
        f"分組欄位 {GROUP_COL} 的有效樣本不足（男={n1}, 女={n2}），"
        "請對照上方次數檢查，把 GROUP_COL 改成真正代表性別的欄位名稱！"
    )

print(f"\n有效分析樣本總數 (N) = {len(df_clean)}")

# 5. 各組描述統計
m1, m2 = g1.mean(), g2.mean()
s1, s2 = g1.std(ddof=1), g2.std(ddof=1)
se1, se2 = s1 / np.sqrt(n1), s2 / np.sqrt(n2)

print("\n=== 各組描述統計 ===")
print(f"男 | n = {n1:3d} | 平均數 = {m1:.4f} | 標準差 = {s1:.4f} | 標準誤 = {se1:.4f}")
print(f"女 | n = {n2:3d} | 平均數 = {m2:.4f} | 標準差 = {s2:.4f} | 標準誤 = {se2:.4f}")

# 6. 獨立樣本 t 檢定（男 - 女）
t_stu, p_stu = stats.ttest_ind(g1, g2, equal_var=True)
df_stu = n1 + n2 - 2

print("\n=== 獨立樣本 t 檢定：Student's t-test (equal_var=True) ===")
print(f"t = {t_stu:.4f}, df = {df_stu}, p = {p_stu:.4f}")

t_wel, p_wel = stats.ttest_ind(g1, g2, equal_var=False)
v1, v2 = s1**2 / n1, s2**2 / n2
df_wel = (v1 + v2) ** 2 / ((v1**2) / (n1 - 1) + (v2**2) / (n2 - 1))

print("\n=== 獨立樣本 t 檢定：Welch's t-test (equal_var=False) ===")
print(f"t = {t_wel:.4f}, df = {df_wel:.4f}, p = {p_wel:.4f}")

# 7. 平均數差與 Cohen's d
mean_diff = m1 - m2
s_pooled = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
cohens_d = mean_diff / s_pooled

print("\n=== 摘要對照（男 - 女）===")
print(f"平均數差 (Mean Diff): {mean_diff:.4f}")
print(f"合併標準差 (Pooled SD): {s_pooled:.4f}")
print(f"Cohen's d: {cohens_d:.4f}")