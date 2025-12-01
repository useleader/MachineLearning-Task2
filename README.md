# MedicalImageClassification项目说明
MedicalImageClassification/
│
├── data/                           # 数据目录
│   ├── raw/                       # 原始数据
│   │   ├── 2-MedImage-TrainSet.zip
│   │   └── 2-MedImage-TestSet.zip
│   ├── processed/                 # 解压后的数据
│   │   ├── train/                 # 训练数据
│   │   │   ├── disease_001.jpg
│   │   │   ├── disease_002.jpg
│   │   │   ├── normal_001.jpg
│   │   │   └── normal_002.jpg
│   │   └── test/                  # 测试数据
│   │       ├── disease_001.jpg
│   │       └── normal_001.jpg
│   └── splits/                    # 数据划分文件
│       ├── train_list.txt         # 训练集文件列表
│       ├── val_list.txt           # 验证集文件列表
│       └── test_list.txt          # 测试集文件列表
│
├── models/                        # 模型定义
│   ├── __init__.py
│   ├── backbone.py               # 主干网络定义
│   ├── classifier.py             # 分类器定义
│   └── model_factory.py          # 模型工厂函数
│
├── datasets/                      # 数据集处理
│   ├── __init__.py
│   ├── medical_dataset.py        # 数据集类定义
│   ├── transforms.py             # 数据增强和预处理
│   └── data_utils.py             # 数据处理工具函数
│
├── training/                      # 训练相关
│   ├── __init__.py
│   ├── trainer.py                # 训练器类
│   ├── losses.py                 # 损失函数定义
│   └── metrics.py                # 评估指标计算
│
├── utils/                         # 工具函数
│   ├── __init__.py
│   ├── logger.py                 # 日志配置
│   ├── visualization.py          # 可视化工具
│   └── config.py                 # 配置管理
│
├── experiments/                   # 实验管理
│   ├── configs/                  # 配置文件
│   │   ├── resnet18_config.yaml
│   │   ├── resnet34_config.yaml
│   │   └── efficientnet_config.yaml
│   └── runs/                     # 实验结果
│       ├── exp_001_resnet18/
│       │   ├── checkpoints/      # 模型检查点
│       │   ├── logs/            # 训练日志
│       │   └── results/         # 结果文件
│       └── exp_002_resnet34/
│
├── notebooks/                     # Jupyter notebooks
│   ├── 01_data_analysis.ipynb    # 数据分析
│   ├── 02_model_comparison.ipynb # 模型对比
│   └── 03_results_visualization.ipynb # 结果可视化
│
├── scripts/                       # 脚本文件
│   ├── prepare_data.py           # 数据预处理脚本
│   ├── train.py                  # 训练脚本
│   ├── evaluate.py               # 评估脚本
│   └── inference.py              # 推理脚本
│
├── ROC/                          # 题目提供的评估代码
│   ├── instruction.txt
│   └── roc_functions.py          # ROC相关函数
│
├── checkpoints/                   # 模型权重保存
│   ├── best_model.pth
│   └── latest_model.pth
│
├── results/                       # 最终结果
│   ├── figures/                  # 图表
│   │   ├── roc_curves.png
│   │   ├── confusion_matrix.png
│   │   └── training_curves.png
│   ├── predictions/              # 预测结果
│   │   └── test_predictions.csv
│   └── reports/                  # 实验报告
│       └── final_report.md
│
├── requirements.txt               # 依赖包列表
├── README.md                     # 项目说明
├── config.yaml                   # 主配置文件
└── main.py                       # 主入口文件