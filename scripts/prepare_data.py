"""
数据准备脚本
"""
import os
import shutil
from pathlib import Path
import logging

from datasets.data_utils import extract_zip_files, organize_medical_images, analyze_image_properties, create_data_splits
from utils.logger import setup_logger

def prepare_data(config):
    """
    数据准备主函数
    
    Args:
        config: 配置字典
    """
    logger = logging.getLogger(__name__)
    # 当通过 main.py 调用时，本模块的 logger 可能尚未配置 handler，这里做一次兜底配置
    if not logger.handlers:
        level = config.get('logging', {}).get('level', 'INFO') if isinstance(config, dict) else 'INFO'
        setup_logger(__name__, level=level)
    
    logger.info("开始数据准备")
    
    # 创建必要的目录
    raw_dir = Path(config['data']['raw_dir'])
    processed_dir = Path(config['data']['processed_dir'])
    train_dir = Path(config['data']['train_dir'])
    test_dir = Path(config['data']['test_dir'])
    splits_dir = Path(config['data']['splits_dir'])
    
    for dir_path in [raw_dir, processed_dir, train_dir, test_dir, splits_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # 步骤1: 解压数据文件（如果有zip文件）
    logger.info("步骤1: 检查并解压数据文件")
    train_zip_files = list(raw_dir.glob('2-MedImage-TrainSet.zip'))
    if train_zip_files:
        logger.info(f"找到 {len(train_zip_files)} 个ZIP文件")
        extract_zip_files(train_zip_files, train_dir)
    else:
        logger.info("未找到ZIP文件，直接使用原始目录")
    test_zip_files = list(raw_dir.glob('2-MedImage-TestSet.zip'))
    if test_zip_files:
        logger.info(f"找到 {len(test_zip_files)} 个ZIP文件")
        extract_zip_files(test_zip_files, test_dir)
    else:
        logger.info("未找到ZIP文件，直接使用原始目录")
        
    # 步骤2: 整理图像文件结构
    logger.info("步骤2: 整理图像文件结构")
    
    # 检查是否已经整理过
    if not (train_dir / 'normal_001.jpg').exists() and not (train_dir / 'disease_001.jpg').exists():
        # 查找图像文件
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            image_files.extend(train_dir.rglob(ext))
        
        if not image_files:
            logger.warning("未找到训练图像文件，请检查数据目录")
            return
        
        logger.info(f"找到 {len(image_files)} 个训练图像文件")
        
        # 复制并重命名文件
        normal_count = 0
        disease_count = 0
        
        for img_file in image_files:
            filename = img_file.name.lower()
            
            # 根据文件名或路径判断类别
            if any(keyword in filename for keyword in ['normal']):
                normal_count += 1
                new_name = f"normal_{normal_count:03d}{img_file.suffix}"
                shutil.copy2(img_file, train_dir / new_name)
                
            elif any(keyword in filename for keyword in ['disease']):
                disease_count += 1
                new_name = f"disease_{disease_count:03d}{img_file.suffix}"
                shutil.copy2(img_file, train_dir / new_name)
                
            else:
                logger.warning(f"无法确定类别的文件: {filename}")
        
        logger.info(f"训练整理完成: 正常图像 {normal_count} 张, 患病图像 {disease_count} 张")
    else:
        logger.info("训练数据已整理，跳过此步骤")
    
    if not (test_dir / 'normal_001.jpg').exists() and not (test_dir / 'disease_001.jpg').exists():
        # 查找图像文件
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            image_files.extend(test_dir.rglob(ext))
        
        if not image_files:
            logger.warning("未找到测试图像文件，请检查数据目录")
            return
        
        logger.info(f"找到 {len(image_files)} 个测试图像文件")
        
        # 复制并重命名文件
        normal_count = 0
        disease_count = 0
        
        for img_file in image_files:
            filename = img_file.name.lower()
            
            # 根据文件名或路径判断类别
            if any(keyword in filename for keyword in ['normal']):
                normal_count += 1
                new_name = f"normal_{normal_count:03d}{img_file.suffix}"
                shutil.copy2(img_file, test_dir / new_name)
                
            elif any(keyword in filename for keyword in ['disease']):
                disease_count += 1
                new_name = f"disease_{disease_count:03d}{img_file.suffix}"
                shutil.copy2(img_file, test_dir / new_name)
                
            else:
                logger.warning(f"无法确定类别的文件: {filename}")
        
        logger.info(f"测试数据整理完成: 正常图像 {normal_count} 张, 患病图像 {disease_count} 张")
    else:
        logger.info("测试数据已整理，跳过此步骤")
        

    # 步骤3: 分析图像属性
    logger.info("步骤3: 分析图像属性")
    stats_train = analyze_image_properties(train_dir)
    
    if stats_train:
        logger.info("训练图像属性分析完成")
        
        # 保存统计信息
        import json
        stats_file = processed_dir / 'image_stats_train.json'
        with open(stats_file, 'w') as f:
            json.dump(stats_train, f, indent=2)
        logger.info(f"训练统计信息已保存到: {stats_file}")
        
    stats_test = analyze_image_properties(test_dir)
    
    if stats_test:
        logger.info("测试图像属性分析完成")
        
        # 保存统计信息
        import json
        stats_file = processed_dir / 'image_stats_test.json'
        with open(stats_file, 'w') as f:
            json.dump(stats_test, f, indent=2)
        logger.info(f"测试统计信息已保存到: {stats_file}")
    
    
    logger.info("=" * 50)
    logger.info("数据准备完成！")
    logger.info(f"处理后的数据保存在: {processed_dir}")
    logger.info("=" * 50)

if __name__ == "__main__":
    # 可以独立运行此脚本
    import yaml
    import argparse
    
    parser = argparse.ArgumentParser(description='准备医学图像数据')
    parser.add_argument('--config', type=str, default='config.yaml', help='配置文件路径')
    
    args = parser.parse_args()
    
    # 加载配置
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 设置日志
    logger = setup_logger('prepare_data', level='INFO')
    
    prepare_data(config)
