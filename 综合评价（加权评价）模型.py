import pandas as pd
import numpy as np

# ==========================================
# 1. 数据录入区（每次比赛只需改这里！）
# ==========================================
data = {
    '方案': ['方案A', '方案B', '方案C'],
    '指标1_原始': [数值1, 数值2, 数值3],
    '指标2_原始': [数值1, 数值2, 数值3],
    # 这里放原始数据列
}
df = pd.DataFrame(data)

# ==========================================
# 2. 派生指标区（如果需要计算人均/比率）
# ==========================================
# df['人均指标'] = df['总量'] / df['人数']
# 如果不需要派生，直接跳过这一步

# ==========================================
# 3. 核心配置（定义哪些是指标，是越大越好还是越小越好）
# ==========================================
config = {
    '人均寝室面积': 'benefit',   # 越大越好
    '人均卫浴面积': 'benefit',   # 越大越好
    '人均建筑面积': 'cost',      # 越小越好
    '房间利用率': 'benefit'     # 越大越好
}

# ==========================================
# 4. 归一化函数（固定模板，不用改）
# ==========================================
def normalize(df, col, mode='benefit'):
    x = df[col].values
    if x.max() == x.min():
        return np.zeros(len(x))  # 全一样就给0
    if mode == 'benefit':
        return (x - x.min()) / (x.max() - x.min())
    else:  # cost
        return (x.max() - x) / (x.max() - x.min())

for col, mode in config.items():
    df[f'{col}_norm'] = normalize(df, col, mode)

# ==========================================
# 5. 熵权法自动算权重（固定模板，不用改）
# ==========================================
norm_cols = [f'{col}_norm' for col in config.keys()]
norm_data = df[norm_cols].values

def entropy_weight(data):
    n, m = data.shape
    # 防分母为0，加极小值
    p = data / (data.sum(axis=0) + 1e-10)
    p = np.where(p == 0, 1e-10, p)  # 防log(0)
    e = -np.sum(p * np.log(p), axis=0) / np.log(n)
    d = 1 - e
    return d / d.sum()

auto_weights = entropy_weight(norm_data)

# ==========================================
# 6. 【进阶】主客观结合（直接在这里微调！）
# ==========================================
# 假如你觉得熵权法给的卫浴权重太高，但你主观觉得寝室更重要，就这样改：
subjective_weights = [0.4, 0.4, 0.1, 0.1]  # 对应上面config的顺序
# 最终权重 = 0.5*客观 + 0.5*主观（组合拳，论文必提！）
final_weights = 0.5 * auto_weights + 0.5 * np.array(subjective_weights)
# 如果不想用组合拳，直接把下面这行换成 final_weights = auto_weights

# ==========================================
# 7. 计算总分并排名
# ==========================================
df['综合得分'] = np.dot(norm_data, final_weights)
df_sorted = df.sort_values('综合得分', ascending=False).reset_index(drop=True)

# ==========================================
# 8. 输出炫酷结果
# ==========================================
print("="*40)
print("🏆 最终排名结果")
print("="*40)
print(df_sorted[['方案', '综合得分']])
print("\n📊 各指标最终权重分配：")
for i, col in enumerate(config.keys()):
    print(f"{col}: {final_weights[i]:.4f}")