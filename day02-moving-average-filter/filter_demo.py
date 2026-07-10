"""
Day 2: 移动平均滤波器 + 频谱分析
目标：理解滤波原理，学会用FFT看频谱
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

# ==================== 生成信号（同Day 1，但加两个频率的噪声） ====================
fs = 1000           # 采样频率
T = 2               # 时长2秒，让频谱更清楚
t = np.arange(0, T, 1/fs)

# 有用信号：5 Hz 正弦波
f_signal = 5
signal = np.sin(2 * np.pi * f_signal * t)

# 噪声1：高频随机噪声（模拟电子热噪声）
np.random.seed(42)
noise_high = 0.4 * np.random.randn(len(t))

# 噪声2：50 Hz 工频干扰（模拟电源干扰，很常见）
f_interference = 50
interference = 0.5 * np.sin(2 * np.pi * f_interference * t)

# 混合信号
y_noisy = signal + noise_high + interference

# ==================== 移动平均滤波器实现 ====================
def moving_average_filter(x, N):
    """
    手动实现移动平均滤波器
    x: 输入信号
    N: 窗口大小（点数）
    """
    y = np.zeros(len(x))
    for i in range(len(x)):
        # 取窗口 [i-N+1, i]，边界做截断处理
        start = max(0, i - N + 1)
        y[i] = np.mean(x[start:i+1])
    return y

# 用不同窗口大小滤波
N1 = 5      # 小窗口：保留更多细节，但去噪弱
N2 = 21     # 大窗口：去噪强，但信号变钝

y_filtered_5 = moving_average_filter(y_noisy, N1)
y_filtered_21 = moving_average_filter(y_noisy, N2)

# ==================== FFT频谱分析 ====================
def plot_spectrum(ax, x, fs, title):
    """
    绘制单边频谱
    """
    N = len(x)
    # FFT
    X = np.fft.fft(x)
    # 取前半部分（单边谱）
    X_half = X[:N//2]
    # 幅度归一化
    mag = np.abs(X_half) / N * 2
    # 频率轴
    freq = np.fft.fftfreq(N, 1/fs)[:N//2]
    
    ax.plot(freq, mag, 'b-', lw=0.8)
    ax.set_xlim(0, 100)  # 只看0-100Hz
    ax.set_xlabel('频率 (Hz)')
    ax.set_ylabel('幅度')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

# ==================== 绘图 ====================
fig = plt.figure(figsize=(14, 10))

# 1. 原始信号时域
ax1 = plt.subplot(3, 2, 1)
ax1.plot(t, signal, 'g-', lw=1.5, label='原始信号')
ax1.set_title('原始有用信号 (5 Hz)')
ax1.set_xlabel('时间 (s)')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 2. 含噪声信号时域
ax2 = plt.subplot(3, 2, 2)
ax2.plot(t, y_noisy, 'r-', lw=0.5, alpha=0.7, label='含噪声')
ax2.set_title('含噪声信号（高频噪声 + 50Hz干扰）')
ax2.set_xlabel('时间 (s)')
ax2.legend()
ax2.grid(True, alpha=0.3)

# 3. 滤波后对比（N=5）
ax3 = plt.subplot(3, 2, 3)
ax3.plot(t, signal, 'g--', lw=1.5, alpha=0.7, label='原始信号')
ax3.plot(t, y_filtered_5, 'b-', lw=1, label=f'N={N1}滤波')
ax3.set_title(f'移动平均滤波 N={N1}')
ax3.set_xlabel('时间 (s)')
ax3.legend()
ax3.grid(True, alpha=0.3)

# 4. 滤波后对比（N=21）
ax4 = plt.subplot(3, 2, 4)
ax4.plot(t, signal, 'g--', lw=1.5, alpha=0.7, label='原始信号')
ax4.plot(t, y_filtered_21, 'b-', lw=1, label=f'N={N2}滤波')
ax4.set_title(f'移动平均滤波 N={N2}')
ax4.set_xlabel('时间 (s)')
ax4.legend()
ax4.grid(True, alpha=0.3)

# 5. 频谱对比：原始 vs 含噪声
ax5 = plt.subplot(3, 2, 5)
plot_spectrum(ax5, y_noisy, fs, '含噪声信号频谱')
# 标出主要频率
ax5.axvline(x=5, color='g', linestyle='--', alpha=0.5, label='5Hz(信号)')
ax5.axvline(x=50, color='r', linestyle='--', alpha=0.5, label='50Hz(干扰)')
ax5.legend()

# 6. 频谱对比：滤波后
ax6 = plt.subplot(3, 2, 6)
plot_spectrum(ax6, y_filtered_21, fs, 'N=21滤波后频谱')
ax6.axvline(x=5, color='g', linestyle='--', alpha=0.5, label='5Hz(保留)')
ax6.legend()

plt.tight_layout()
plt.savefig('day02_filter_analysis.png', dpi=150, bbox_inches='tight')
plt.show()

# ==================== 定量评估 ====================
print("\n" + "="*50)
print("滤波效果定量分析")
print("="*50)

# 计算信噪比（用最后1秒稳定段估算，避开启动瞬态）
stable_start = int(fs)  # 从1秒后开始
mse_5 = np.mean((signal[stable_start:] - y_filtered_5[stable_start:])**2)
mse_21 = np.mean((signal[stable_start:] - y_filtered_21[stable_start:])**2)

print(f"原始信号功率: {np.var(signal):.4f}")
print(f"加噪声后信号与原始信号的MSE: {np.mean((signal - y_noisy)**2):.4f}")
print(f"N=5 滤波后MSE: {mse_5:.4f}")
print(f"N=21 滤波后MSE: {mse_21:.4f}")
print(f"\nN=21 相比未滤波，误差降低: {(1 - mse_21/np.mean((signal - y_noisy)**2))*100:.1f}%")