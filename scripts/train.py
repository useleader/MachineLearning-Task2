"""
训练脚本
"""
import argparse
import yaml
import torch
from pathlib import Path
import logging
import os

from utils.config import load_config, save_config
from utils.logger import setup_logger

from datasets.medical_dataset import MedicalImageDataModule
from datasets.transforms import MedicalImageTransforms
from models.model_factory import ModelFactory
from training.trainer import MedicalImageTrainer

def main():
    parser = argparse.ArgumentParser(description='医学图像分类模型训练')
    parser.add_argument('--config', type=str, default='config.yaml', help='配置文件路径')
    parser.add_argument('--experiment', type=str, help='实验名称，如未指定则自动生成')
    parser.add_argument('--resume', type=str, help='恢复训练的检查点路径')
    parser.add_argument('--gpu', type=int, help='指定GPU ID')
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 设置GPU
    if args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    
    # 生成实验名称
    if args.experiment:
        experiment_name = args.experiment
    else:
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        experiment_name = f"{config['model']['backbone']}_{timestamp}"
    
    # 设置日志
    logger = setup_logger(
        'train', 
        level=config['logging']['level'], 
        log_file=f"logs/train_{experiment_name}.log"
    )
    
    logger.info("=" * 60)
    logger.info("开始医学图像分类模型训练")
    logger.info("=" * 60)
    logger.info(f"实验名称: {experiment_name}")
    logger.info(f"配置文件: {args.config}")
    
    # 设置随机种子
    # set_seed(config['project']['seed'])
    # logger.info(f"设置随机种子: {config['project']['seed']}")
    
    # 检查数据目录
    train_data_dir = config['data'].get('train_dir', 'data/processed/train')
    val_data_dir = config['data'].get('val_dir', 'data/processed/val')
    
    if not os.path.exists(train_data_dir):
        logger.error(f"训练数据目录不存在: {train_data_dir}")
        logger.info("请先运行 python scripts/prepare_data.py 准备数据")
        return
    
    # 创建数据模块
    logger.info("设置数据加载器...")
    data_module = MedicalImageDataModule(config)
    
    # 创建数据变换
    train_transform = MedicalImageTransforms.get_train_transforms(
        image_size=config['data']['image_size'],
        augmentation_strength=config['data'].get('augmentation_strength', 'medium')
    )
    
    val_transform = MedicalImageTransforms.get_val_transforms(
        image_size=config['data']['image_size']
    )
    
    # 设置数据集
    data_module.setup(train_transform, val_transform)
    
    # 创建数据加载器
    train_dataloader = data_module.get_train_dataloader(
        use_weighted_sampling=config['data'].get('weighted_sampling', True)
    )
    
    val_dataloader = None
    if os.path.exists(val_data_dir):
        val_dataloader = data_module.get_val_dataloader()
    
    logger.info(f"训练样本数: {len(train_dataloader.dataset)}")
    if val_dataloader:
        logger.info(f"验证样本数: {len(val_dataloader.dataset)}")
    
    # 创建模型
    logger.info("创建模型...")
    model = ModelFactory.create_model(config)
    
    # 显示模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"模型参数: 总计 {total_params:,}, 可训练 {trainable_params:,}")
    
    # 创建训练器
    logger.info("创建训练器...")
    trainer = MedicalImageTrainer(config, experiment_name)
    trainer.setup(model, train_dataloader, val_dataloader)
    
    # 保存配置文件到实验目录
    config_save_path = trainer.experiment_dir / 'config.yaml'
    save_config(config, config_save_path)
    logger.info(f"配置文件已保存到: {config_save_path}")
    
    # 开始训练或恢复训练
    try:
        if args.resume:
            trainer.resume_training(args.resume)
        
        trainer.train()
        
    except KeyboardInterrupt:
        logger.info("训练被用户中断")
    except Exception as e:
        logger.error(f"训练过程中出现错误: {str(e)}", exc_info=True)
        raise
    
    logger.info("训练脚本执行完成")

if __name__ == "__main__":
    main()
