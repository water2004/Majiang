import torch
import torch.nn as nn  # 添加nn模块导入
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torchviz import make_dot
from torchsummary import summary  # 修正torchsummary导入方式
from model import RES_CNN_MODEL  # 确保模型文件存在

# 定义设备变量（与模型定义保持一致）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def plot_model_architecture(model, input_tensor, save_path="model_architecture.png"):
    """可视化模型计算图"""
    model.eval()
    out = model(input_tensor)
    dot = make_dot(out, params=dict(model.named_parameters()))
    dot.format = 'png'
    dot.render(save_path, view=False)
    print(f"Model architecture saved to {save_path}")


def plot_parameter_distribution(model, save_dir="./param_plots"):
    """绘制各层参数分布直方图"""
    import os
    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(15, 20))
    plot_idx = 1

    for name, param in model.named_parameters():
        if param.requires_grad and 'weight' in name:
            plt.subplot(6, 3, plot_idx)
            weights = param.data.cpu().numpy().flatten()

            sns.histplot(weights, bins=50, kde=True)
            plt.title(f"{name} Distribution")
            plt.xlabel("Weight Value")
            plt.ylabel("Frequency")

            plot_idx += 1
            if plot_idx > 18:
                break

    plt.tight_layout()
    plt.savefig(f"{save_dir}/weight_distributions.png")
    plt.close()
    print(f"Weight distributions saved to {save_dir}/weight_distributions.png")


def visualize_conv_filters(model, save_dir="./conv_filters"):
    """可视化卷积层滤波器"""
    import os
    os.makedirs(save_dir, exist_ok=True)

    conv_layers = [module for module in model.modules()
                   if isinstance(module, nn.Conv1d)]

    for layer_idx, conv in enumerate(conv_layers):
        weights = conv.weight.data.cpu().numpy()
        num_filters = weights.shape[0]

        plt.figure(figsize=(15, 10))
        for i in range(num_filters):
            plt.subplot(8, 8, i+1)
            filter_weights = weights[i, 0, :]
            plt.plot(filter_weights)
            plt.axis('off')
            if i >= 63:
                break

        plt.suptitle(f"Conv Layer {layer_idx+1} Filters", y=0.92)
        plt.savefig(f"{save_dir}/conv_layer_{layer_idx+1}_filters.png")
        plt.close()

    print(f"Conv filters visualization saved to {save_dir}")


def print_model_summary(model, input_size=(128, 69)):
    """打印模型参数统计信息"""
    summary(model.to(device), input_size=input_size)


def main():
    # 初始化模型
    model = RES_CNN_MODEL().to(device)

    # 创建示例输入（确保与设备一致）
    dummy_input = torch.randn(16, 69).to(device)

    # 执行可视化流程
    plot_model_architecture(model, dummy_input)
    print_model_summary(model, input_size=(69,))
    plot_parameter_distribution(model)
    visualize_conv_filters(model)


if __name__ == "__main__":
    main()
