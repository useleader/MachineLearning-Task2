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
    zip_files = list(raw_dir.glob('*.zip'))
    if zip_files:
        logger.info(f"找到 {len(zip_files)} 个ZIP文件")
        extract_zip_files(zip_files, raw_dir / 'extracted')
        source_dir = raw_dir / 'extracted'
    else:
        logger.info("未找到ZIP文件，直接使用原始目录")
        source_dir = raw_dir
    
    # 步骤2: 整理图像文件结构
    logger.info("步骤2: 整理图像文件结构")
    
    # 检查是否已经整理过
    if not (train_dir / 'normal_001.jpg').exists() and not (train_dir / 'disease_001.jpg').exists():
        # 查找图像文件
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            image_files.extend(source_dir.rglob(ext))
        
        if not image_files:
            logger.warning("未找到图像文件，请检查数据目录")
            return
        
        logger.info(f"找到 {len(image_files)} 个图像文件")
        
        # 复制并重命名文件
        normal_count = 0
        disease_count = 0
        
        for img_file in image_files:
            filename = img_file.name.lower()
            
            # 根据文件名或路径判断类别
            if any(keyword in filename for keyword in ['normal', 'healthy', '正常']):
                normal_count += 1
                new_name = f"normal_{normal_count:03d}{img_file.suffix}"
                shutil.copy2(img_file, train_dir / new_name)
                
            elif any(keyword in filename for keyword in ['disease', 'abnormal', 'pathology', '疾病', '异常']):
                disease_count += 1
                new_name = f"disease_{disease_count:03d}{img_file.suffix}"
                shutil.copy2(img_file, train_dir / new_name)
                
            else:
                logger.warning(f"无法确定类别的文件: {filename}")
        
        logger.info(f"整理完成: 正常图像 {normal_count} 张, 患病图像 {disease_count} 张")
    else:
        logger.info("数据已整理，跳过此步骤")
    
    # 步骤3: 分析图像属性
    logger.info("步骤3: 分析图像属性")
    stats = analyze_image_properties(train_dir)
    
    if stats:
        logger.info("图像属性分析完成")
        
        # 保存统计信息
        import json
        stats_file = processed_dir / 'image_stats.json'
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        logger.info(f"统计信息已保存到: {stats_file}")
    
    # 步骤4: 创建数据集划分
    logger.info("步骤4: 创建数据集划分")
    
    val_split = config['data'].get('val_split', 0.2)
    splits_info = create_data_splits(
        data_dir=train_dir,
        splits_dir=splits_dir,
        val_split=val_split,
        random_state=config['project']['seed']
    )
    
    # 步骤5: 根据划分创建训练和验证集目录
    logger.info("步骤5: 创建训练和验证集目录")
    
    train_split_dir = processed_dir / 'train'
    val_split_dir = processed_dir / 'val'
    
    train_split_dir.mkdir(exist_ok=True)
    val_split_dir.mkdir(exist_ok=True)
    
    # 复制训练集文件
    if 'train' in splits_info and splits_info['train']['files']:
        for filename in splits_info['train']['files']:
            src = train_dir / filename
            dst = train_split_dir / filename
            if src.exists():
                shutil.copy2(src, dst)
        logger.info(f"训练集: {len(splits_info['train']['files'])} 个文件")
    
    # 复制验证集文件
    if 'val' in splits_info and splits_info['val']['files']:
        for filename in splits_info['val']['files']:
            src = train_dir / filename
            dst = val_split_dir / filename
            if src.exists():
                shutil.copy2(src, dst)
        logger.info(f"验证集: {len(splits_info['val']['files'])} 个文件")
    
    # 步骤6: 检查测试集
    logger.info("步骤6: 检查测试集")
    
    test_files = list(test_dir.glob('*.jpg')) + list(test_dir.glob('*.png'))
    if test_files:
        logger.info(f"测试集: {len(test_files)} 个文件")
        # 分析测试集
        test_stats = analyze_image_properties(test_dir)
        if test_stats:
            test_stats_file = processed_dir / 'test_stats.json'
            with open(test_stats_file, 'w') as f:
                json.dump(test_stats, f, indent=2)
    else:
        logger.info("未找到测试集文件")
    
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
