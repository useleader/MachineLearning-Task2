"""
评估脚本
"""
import argparse
import yaml
import torch
import numpy as np
from pathlib import Path
import logging
import json

from utils.config import load_config
from utils.logger import setup_logger
# from utils.reproducibility import set_seed
from datasets.medical_dataset import MedicalImageDataModule
from datasets.transforms import MedicalImageTransforms
from models.model_factory import ModelFactory
# from evaluation.evaluator import ModelEvaluator

def main():
    parser = argparse.ArgumentParser(description='医学图像分类模型评估')
    parser.add_argument('--config', type=str, default='config.yaml', help='配置文件路径')
    parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点路径')
    parser.add_argument('--data-dir', type=str, help='测试数据目录，如未指定则使用配置文件中的test_dir')
    parser.add_argument('--output-dir', type=str, help='结果输出目录')
    parser.add_argument('--tta', action='store_true', help='使用测试时增强(TTA)')
    parser.add_argument('--gpu', type=int, help='指定GPU ID')
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 设置GPU
    if args.gpu is not None:
        import os
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 输出目录
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        checkpoint_dir = Path(args.checkpoint).parent.parent  # experiments/exp_name/checkpoints -> experiments/exp_name
        output_dir = checkpoint_dir / 'evaluation_results'
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 设置日志
    logger = setup_logger(
        'evaluate', 
        level='INFO',
        log_file=output_dir / 'evaluation.log'
    )
    
    logger.info("=" * 60)
    logger.info("开始模型评估")
    logger.info("=" * 60)
    logger.info(f"模型检查点: {args.checkpoint}")
    logger.info(f"输出目录: {output_dir}")
    logger.info(f"使用设备: {device}")
    
    # 设置随机种子
    # set_seed(config['project']['seed'])
    
    # 数据目录
    if args.data_dir:
        test_data_dir = args.data_dir
    else:
        test_data_dir = config['data']['test_dir']
    
    if not Path(test_data_dir).exists():
        logger.error(f"测试数据目录不存在: {test_data_dir}")
        return
    
    # 创建数据模块
    logger.info("加载测试数据...")
    
    # 临时修改配置中的测试目录
    config['data']['test_dir'] = test_data_dir
    data_module = MedicalImageDataModule(config)
    
    # 创建数据变换
    if args.tta:
        logger.info("使用测试时增强(TTA)")
        transforms = MedicalImageTransforms.get_tta_transforms(
            image_size=config['data']['image_size'],
            num_augments=config['evaluation'].get('tta_augments', 5)
        )
    else:
        transforms = MedicalImageTransforms.get_val_transforms(
            image_size=config['data']['image_size']
        )
    
    data_module.setup(val_transform=transforms)
    test_dataloader = data_module.get_test_dataloader()
    
    logger.info(f"测试样本数: {len(test_dataloader.dataset)}")
    
    # 加载模型
    logger.info("加载模型...")
    model = ModelFactory.load_model(args.checkpoint, config, device)
    model.eval()
    
    # # 创建评估器
    # evaluator = ModelEvaluator(config, save_dir=output_dir)
    
    # # 执行评估
    # logger.info("开始评估...")
    
    # if args.tta:
    #     # TTA评估
    #     results = evaluator.evaluate_with_tta(model, test_dataloader, device)
    # else:
    #     # 标准评估
    #     results = evaluator.evaluate(model, test_dataloader, device)
    
    # # 保存详细结果
    # results_file = output_dir / 'evaluation_results.json'
    # with open(results_file, 'w') as f:
    #     # 将numpy类型转换为Python原生类型以便JSON序列化
    #     serializable_results = {}
    #     for key, value in results.items():
    #         if isinstance(value, np.ndarray):
    #             serializable_results[key] = value.tolist()
    #         elif isinstance(value, (np.int64, np.int32)):
    #             serializable_results[key] = int(value)
    #         elif isinstance(value, (np.float64, np.float32)):
    #             serializable_results[key] = float(value)
    #         else:
    #             serializable_results[key] = value
        
    #     json.dump(serializable_results, f, indent=2)
    
    # logger.info(f"详细结果已保存到: {results_file}")
    
    # # 打印主要指标
    # logger.info("=" * 50)
    # logger.info("评估结果")
    # logger.info("=" * 50)
    
    # main_metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    # for metric in main_metrics:
    #     if metric in results:
    #         logger.info(f"{metric.upper()}: {results[metric]:.4f}")
    
    # if 'confusion_matrix' in results:
    #     logger.info("\n混淆矩阵:")
    #     cm = results['confusion_matrix']
    #     logger.info(f"TN: {cm[0][0]:4d}  FP: {cm[0][1]:4d}")
    #     logger.info(f"FN: {cm[1][0]:4d}  TP: {cm[1][1]:4d}")
    
    # if 'classification_report' in results:
    #     logger.info("\n分类报告:")
    #     logger.info(results['classification_report'])
    
    # logger.info("=" * 50)
    # logger.info("评估完成！")
    # logger.info(f"所有结果已保存到: {output_dir}")
    # logger.info("=" * 50)

if __name__ == "__main__":
    main()
