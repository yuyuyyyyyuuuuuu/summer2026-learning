"""
Day 1: 信号处理 Hello World
目标：生成正弦波，加噪声，画出来
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False
# 参数
fs = 1000       # 采样频率 Hz
T = 1           # 时长 秒
f = 5           # 信号频率 Hz

# 时间轴
t = np.arange(0, T, 1/fs)

# 原始信号
y = np.sin(2 * np.pi * f * t)

# 加噪声（模拟真实传感器）
np.random.seed(42)
noise = 0.3 * np.random.randn(len(t))
y_noisy = y + noise

# 画图
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(t, y, 'b-', lw=1.5)
axes[0].set_title('原始信号 (5 Hz)')
axes[0].set_xlabel('时间 (s)')
axes[0].grid(True, alpha=0.3)

axes[1].plot(t, y_noisy, 'r-', lw=1, alpha=0.7)
axes[1].set_title('加噪声信号 (模拟传感器)')
axes[1].set_xlabel('时间 (s)')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('day01_signal_plot.png', dpi=150)
plt.show()

print("Day 1 完成")
print(f"采样点数: {len(t)}, 信噪比约: {20*np.log10(np.std(y)/np.std(noise)):.1f} dB")