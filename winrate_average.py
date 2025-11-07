import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import os
import time
import json

# 默认配置参数
DEFAULT_CONFIG = {
    "window_size": 5,        # 可自定义滑动窗口大小
    "line_color": "#FF6B6B", # 曲线颜色（HEX格式）
    "fig_width": 14,         # 窗口宽度（英寸）
    "fig_height": 7,         # 窗口高度（英寸）
    "refresh_interval": 10   # 刷新频率（秒）
}

def load_config():
    """动态加载配置文件"""
    config_path = 'plot_config.json'
    if not os.path.exists(config_path):
        with open(config_path, 'w') as f:
            json.dump(DEFAULT_CONFIG, f, indent=2)
    with open(config_path) as f:
        return json.load(f)

def load_winrate():
    """加载最新的胜率数据"""
    return np.load('training_history.npy', allow_pickle=True).item()['winrate']

def calculate_moving_avg(data, window):
    """带异常处理的滑动平均计算"""
    try:
        return [np.mean(data[max(0,i-window+1):i+1]) for i in range(len(data))]
    except Exception as e:
        print(f"计算错误: {e}")
        return []

def dynamic_ylim(data):
    """智能纵轴范围计算"""
    if not data: return 0, 100
    current_max = max(data)
    padding = max(10, current_max*0.15)  # 至少10%的留白
    return 0, min(current_max + padding, 100)

def monitor():
    """主监控循环"""
    plt.ion()
    fig = plt.figure(figsize=(14,7))
    ax = fig.add_subplot(111)
    text_box = None
    last_config = load_config()
    
    try:
        while True:
            # 检查配置更新
            current_config = load_config()
            if current_config != last_config:
                fig.set_size_inches(current_config['fig_width'], current_config['fig_height'])
                last_config = current_config
            
            # 加载数据并计算
            winrates = load_winrate()
            window = current_config['window_size']
            averages = calculate_moving_avg(winrates, window)
            
            # 清空画布重绘
            ax.clear()
            if winrates:
                # 绘制原始数据
                ax.plot(winrates, 'o--', alpha=0.3, markersize=4, label='Raw Data')
                
                # 绘制移动平均线
                x_centers = np.arange(len(winrates)) - (window-1)/2
                line, = ax.plot(x_centers, averages,
                              color=current_config['line_color'],
                              linewidth=2.5,
                              label=f'Moving Average (Window={window})')
                
                # 显示最后平均值
                if text_box: text_box.remove()
                text_box = ax.text(0.98, 0.96,
                                 f'Current MA: {averages[-1]:.1f}%',
                                 transform=ax.transAxes,
                                 ha='right', va='top',
                                 color=line.get_color(),
                                 bbox=dict(facecolor='white', alpha=0.9, edgecolor='none'))
            
            # 设置图表元素
            ax.set_ylim(dynamic_ylim(winrates))
            ax.yaxis.set_major_formatter(PercentFormatter())
            ax.set_title(f'Real-time Win Rate Monitor [Last update: {time.strftime("%H:%M:%S")}]')
            ax.set_xlabel('Training Epoch')
            ax.set_ylabel('Win Rate (%)')
            ax.grid(True, alpha=0.3)
            ax.legend(loc='lower right')
            
            plt.pause(current_config['refresh_interval'])
            
    except KeyboardInterrupt:
        print("\n监控已终止")

if __name__ == "__main__":
    monitor()