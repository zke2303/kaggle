"""
绘图工具模块

提供训练过程中的可视化功能：
- plot_evaluation_metrics: 绘制训练评估指标图（损失、精度、召回率）
- plot_annotation_pair_plot: 绘制数据集标注框特征分布图
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import yaml


def plot_evaluation_metrics(results_csv_path, save_path=None):
    """
    绘制评估指标图：
    - 蓝色曲线：训练损失（Train Loss）
    - 橙色曲线：验证损失（Validation Loss）
    - 绿色虚线：精度（Precision）
    - 红色虚线：召回率（Recall）
    
    Args:
        results_csv_path: results.csv文件路径
        save_path: 保存图片的路径，如果为None则保存在CSV同目录下
    """
    # 读取CSV文件
    df = pd.read_csv(results_csv_path)
    
    # 提取epoch作为x轴
    epochs = df['epoch'].values
    
    # 计算总训练损失（box_loss + cls_loss + dfl_loss）
    train_loss = (df['train/box_loss'] + df['train/cls_loss'] + df['train/dfl_loss']).values
    
    # 计算总验证损失（box_loss + cls_loss + dfl_loss）
    val_loss = (df['val/box_loss'] + df['val/cls_loss'] + df['val/dfl_loss']).values
    
    # 提取精度和召回率
    precision = df['metrics/precision(B)'].values
    recall = df['metrics/recall(B)'].values
    
    # 创建图表，匹配参考图的样式
    fig, ax1 = plt.subplots(figsize=(12, 7))
    
    # 绘制损失曲线（使用左侧y轴）- 蓝色和橙色实线
    line1 = ax1.plot(epochs, train_loss, 'b-', linewidth=2.5, label='Train Loss', alpha=0.9)
    line2 = ax1.plot(epochs, val_loss, color='orange', linestyle='-', linewidth=2.5, label='Validation Loss', alpha=0.9)
    
    # 设置左侧y轴（Loss）
    ax1.set_xlabel('Epoch', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Loss', fontsize=13, fontweight='bold', color='black')
    ax1.tick_params(axis='y', labelcolor='black', labelsize=11)
    ax1.tick_params(axis='x', labelsize=11)
    
    # 设置Loss的y轴范围，根据数据自动调整但保持合理范围
    loss_max = max(train_loss.max(), val_loss.max())
    loss_min = min(train_loss.min(), val_loss.min())
    ax1.set_ylim([max(0, loss_min - 0.1), loss_max * 1.1])
    ax1.grid(True, alpha=0.4, linestyle='--', linewidth=0.8)
    
    # 创建右侧y轴用于精度和召回率
    ax2 = ax1.twinx()
    
    # 绘制精度和召回率曲线 - 绿色和红色虚线
    line3 = ax2.plot(epochs, precision, 'g--', linewidth=2.5, label='Precision', alpha=0.9, dashes=(5, 3))
    line4 = ax2.plot(epochs, recall, 'r--', linewidth=2.5, label='Recall', alpha=0.9, dashes=(5, 3))
    
    # 设置右侧y轴（Precision/Recall）
    ax2.set_ylabel('Precision / Recall', fontsize=13, fontweight='bold', color='black')
    ax2.tick_params(axis='y', labelcolor='black', labelsize=11)
    
    # 设置Precision/Recall的y轴范围，根据数据自动调整
    metric_min = min(precision.min(), recall.min())
    metric_max = max(precision.max(), recall.max())
    # 确保y轴范围合理，参考图中是0.4-1.1
    ax2.set_ylim([max(0, metric_min - 0.1), min(1.2, metric_max * 1.1)])
    
    # 设置标题 - 可以自定义，默认使用WIoU Loss
    plt.title('YOLOv8 Training Process (WIoU Loss)', fontsize=15, fontweight='bold', pad=25)
    
    # 合并图例，放在右上角
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=11, 
               framealpha=0.95, edgecolor='black', frameon=True)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    if save_path is None:
        save_path = Path(results_csv_path).parent / 'evaluation_metrics.png'
    else:
        save_path = Path(save_path)
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"评估指标图已保存至: {save_path}")
    plt.close()


def plot_annotation_pair_plot(data_yaml_path, save_path=None, split='train', max_samples=10000):
    """
    绘制符合要求的特征分布图（Pair Plot）：
    - 变量：x_center, y_center, width, height
    - 对角线：直方图（分布）
    - 下三角：2D直方图/散点密度图
    - 上三角：隐藏
    
    Args:
        data_yaml_path: 数据集yaml配置文件路径
        save_path: 保存图片的路径
        split: 数据集分割（train/val/test）
        max_samples: 最大采样数量
    """
    import random
    
    # 读取数据集配置
    with open(data_yaml_path, 'r', encoding='utf-8') as f:
        data_config = yaml.safe_load(f)
    
    dataset_path = Path(data_config['path'])
    labels_dir = dataset_path / 'labels' / split
    
    if not labels_dir.exists():
        print(f"错误: 标注目录不存在: {labels_dir}")
        return
    
    # 收集所有标注框数据
    all_boxes = []
    label_files = list(labels_dir.glob('*.txt'))
    
    print(f"正在读取标注文件... (共 {len(label_files)} 个文件)")
    sample_files = label_files[:min(len(label_files), max_samples // 10)] if max_samples else label_files
    
    for label_file in sample_files:
        try:
            with open(label_file, 'r', encoding='utf-8') as f:
                lines = f.read().strip().splitlines()
                for line in lines:
                    if not line.strip(): continue
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        # parts[0] is class_id, but we focus on box dims
                        x = float(parts[1])
                        y = float(parts[2])
                        w = float(parts[3])
                        h = float(parts[4])
                        all_boxes.append({'x': x, 'y': y, 'width': w, 'height': h})
        except Exception:
            continue
    
    if not all_boxes:
        print("错误: 未找到任何标注框")
        return
        
    if len(all_boxes) > max_samples:
        all_boxes = random.sample(all_boxes, max_samples)
        
    df = pd.DataFrame(all_boxes)
    plot_vars = ['x', 'y', 'width', 'height']
    data = df[plot_vars]
    
    # 创建图表
    n_vars = len(plot_vars)
    fig, axes = plt.subplots(n_vars, n_vars, figsize=(12, 12))
    
    # 设置整体风格
    plt.subplots_adjust(wspace=0.1, hspace=0.1)
    
    # 颜色设置
    hist_color = '#3498db'  # 蓝色
    hist_edge = '#2980b9'
    
    for i in range(n_vars):
        for j in range(n_vars):
            ax = axes[i, j]
            var_i = plot_vars[i]
            var_j = plot_vars[j]
            
            # 隐藏所有刻度标签，最后再统一处理边缘的标签
            ax.xaxis.set_visible(False)
            ax.yaxis.set_visible(False)
            
            if i == j:
                # 对角线：直方图
                ax.hist(data[var_i], bins=30, color=hist_color, edgecolor=hist_edge, alpha=0.9, density=True)
                # 隐藏顶部和右侧脊柱
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.spines['left'].set_visible(False) # 内部直方图通常不显示y轴脊柱
            elif i > j:
                # 下三角：散点图/密度图
                # 风格参考：密度图
                ax.hist2d(data[var_j], data[var_i], bins=50, cmap='Blues', density=True)
            else:
                # 上三角：隐藏
                ax.axis('off')
                
    # 设置外围标签
    for i in range(n_vars):
        # 左侧y轴标签
        if i > 0:
             axes[i, 0].set_ylabel(plot_vars[i], fontsize=12, fontweight='bold', labelpad=10)
             axes[i, 0].yaxis.set_visible(True)
             axes[i, 0].set_yticks([])
             
        # 底部x轴标签
        axes[-1, i].set_xlabel(plot_vars[i], fontsize=12, fontweight='bold', labelpad=10)
        axes[-1, i].xaxis.set_visible(True)
        axes[-1, i].set_xticks([])

    if save_path is None:
        save_path = Path('feature_pair_plot.png')
    else:
        save_path = Path(save_path)
        
    plt.suptitle('Dataset Feature Distribution', fontsize=16, y=0.95)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"特征分布图已保存至: {save_path}")
    plt.close()
    
    # 打印简要统计
    print("数据统计:")
    print(data.describe())
