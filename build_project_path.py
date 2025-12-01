#!/usr/bin/env python3
"""
项目结构生成脚本
根据MedicalImageClassification项目需求创建对应的目录和文件结构
"""

import os
import argparse
from pathlib import Path

def create_project_structure(base_dir="MedicalImageClassification"):
    """创建项目目录结构"""
    
    # 定义目录结构
    dirs = [
        # 数据目录
        "data/raw",
        "data/processed/train",
        "data/processed/test", 
        "data/splits",
        
        # 模型目录
        "models",
        
        # 数据集处理
        "datasets",
        
        # 训练相关
        "training",
        
        # 工具函数
        "utils",
        
        # 实验管理
        "experiments/configs",
        "experiments/runs/exp_001_resnet18/checkpoints",
        "experiments/runs/exp_001_resnet18/logs", 
        "experiments/runs/exp_001_resnet18/results",
        "experiments/runs/exp_002_resnet34/checkpoints",
        "experiments/runs/exp_002_resnet34/logs",
        "experiments/runs/exp_002_resnet34/results",
        
        # Jupyter notebooks
        "notebooks",
        
        # 脚本文件
        "scripts",
        
        # ROC评估代码
        "ROC",
        
        # 模型权重
        "checkpoints",
        
        # 结果目录
        "results/figures",
        "results/predictions", 
        "results/reports"
    ]
    
    # 定义需要创建的文件
    files = {
        # 模型文件
        "models/__init__.py": "# 模型包初始化文件",
        "models/backbone.py": "# 主干网络定义",
        "models/classifier.py": "# 分类器定义", 
        "models/model_factory.py": "# 模型工厂函数",
        
        # 数据集文件
        "datasets/__init__.py": "# 数据集包初始化文件",
        "datasets/medical_dataset.py": "# 数据集类定义",
        "datasets/transforms.py": "# 数据增强和预处理",
        "datasets/data_utils.py": "# 数据处理工具函数",
        
        # 训练文件
        "training/__init__.py": "# 训练包初始化文件", 
        "training/trainer.py": "# 训练器类",
        "training/losses.py": "# 损失函数定义",
        "training/metrics.py": "# 评估指标计算",
        
        # 工具文件
        "utils/__init__.py": "# 工具包初始化文件",
        "utils/logger.py": "# 日志配置",
        "utils/visualization.py": "# 可视化工具", 
        "utils/config.py": "# 配置管理",
        
        # 实验配置文件
        "experiments/configs/resnet18_config.yaml": "# ResNet18配置",
        "experiments/configs/resnet34_config.yaml": "# ResNet34配置", 
        "experiments/configs/efficientnet_config.yaml": "# EfficientNet配置",
        
        # 脚本文件
        "scripts/prepare_data.py": "# 数据预处理脚本",
        "scripts/train.py": "# 训练脚本",
        "scripts/evaluate.py": "# 评估脚本", 
        "scripts/inference.py": "# 推理脚本",
        
        # Notebooks文件
        "notebooks/01_data_analysis.ipynb": "# 数据分析notebook",
        "notebooks/02_model_comparison.ipynb": "# 模型对比notebook",
        "notebooks/03_results_visualization.ipynb": "# 结果可视化notebook",
        
        # ROC文件
        "ROC/instruction.txt": "# ROC评估说明",
        "ROC/roc_functions.py": "# ROC相关函数",
        
        # 项目配置文件
        "requirements.txt": "# 项目依赖",
        "README.md": "# MedicalImageClassification项目说明",
        "config.yaml": "# 主配置文件", 
        "main.py": "# 主入口文件"
    }
    
    # 数据划分文件（空文件）
    data_split_files = [
        "data/splits/train_list.txt",
        "data/splits/val_list.txt", 
        "data/splits/test_list.txt"
    ]
    
    # 创建基础目录
    base_path = Path(base_dir)
    base_path.mkdir(exist_ok=True)
    print(f"创建项目根目录: {base_path.absolute()}")
    
    # 创建所有目录
    for dir_path in dirs:
        full_dir_path = base_path / dir_path
        full_dir_path.mkdir(parents=True, exist_ok=True)
        print(f"创建目录: {full_dir_path}")
    
    # 创建Python文件和其他文本文件
    for file_path, content in files.items():
        full_file_path = base_path / file_path
        with open(full_file_path, 'w', encoding='utf-8') as f:
            f.write(content + "\n")
        print(f"创建文件: {full_file_path}")
    
    # 创建空的数据划分文件
    for file_path in data_split_files:
        full_file_path = base_path / file_path
        full_file_path.touch()  # 创建空文件
        print(f"创建空文件: {full_file_path}")
    
    # 创建占位符的模型权重文件（空文件）
    checkpoint_files = [
        "checkpoints/best_model.pth",
        "checkpoints/latest_model.pth"
    ]
    
    for file_path in checkpoint_files:
        full_file_path = base_path / file_path
        full_file_path.touch()
        print(f"创建占位文件: {full_file_path}")
    
    # 创建结果目录的示例文件
    result_files = {
        "results/figures/roc_curves.png": "# ROC曲线图占位符",
        "results/figures/confusion_matrix.png": "# 混淆矩阵图占位符", 
        "results/figures/training_curves.png": "# 训练曲线图占位符",
        "results/predictions/test_predictions.csv": "# 测试预测结果占位符",
        "results/reports/final_report.md": "# 最终实验报告"
    }
    
    for file_path, content in result_files.items():
        full_file_path = base_path / file_path
        with open(full_file_path, 'w', encoding='utf-8') as f:
            f.write(content + "\n")
        print(f"创建结果文件: {full_file_path}")
    
    print(f"\n项目结构创建完成！")
    print(f"项目位置: {base_path.absolute()}")
    print(f"总创建目录数: {len(dirs)}")
    print(f"总创建文件数: {len(files) + len(data_split_files) + len(checkpoint_files) + len(result_files)}")

def main():
    parser = argparse.ArgumentParser(description='生成MedicalImageClassification项目结构')
    parser.add_argument('--base-dir', default='MedicalImageClassification', 
                       help='项目根目录名称（默认: MedicalImageClassification）')
    parser.add_argument('--overwrite', action='store_true',
                       help='是否覆盖已存在的目录')
    
    args = parser.parse_args()
    
    if Path(args.base_dir).exists() and not args.overwrite:
        response = input(f"目录 '{args.base_dir}' 已存在，是否覆盖？(y/n): ")
        if response.lower() != 'y':
            print("操作已取消")
            return
    
    try:
        create_project_structure(args.base_dir)
        print("\n🎉 项目结构生成成功！")
        print("\n下一步：")
        print("1. 将训练数据放入 data/raw/ 目录")
        print("2. 安装依赖: pip install -r requirements.txt") 
        print("3. 运行数据准备脚本: python scripts/prepare_data.py")
        print("4. 开始训练: python scripts/train.py")
        
    except Exception as e:
        print(f"❌ 创建项目结构时出错: {e}")

if __name__ == "__main__":
    main()