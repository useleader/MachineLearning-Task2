"""
数据处理工具函数
"""
import os
import shutil
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import logging
from sklearn.model_selection import train_test_split
import json
from utils.logger import setup_logger
logger = logging.getLogger(__name__)

def extract_zip_files(zip_paths, extract_dir):
    """
    解压zip文件
    
    Args:
        zip_paths: zip文件路径列表或单个路径
        extract_dir: 解压目录
    """
    if not logger.handlers:
        setup_logger(__name__, level='INFO')
    
    if isinstance(zip_paths, (str, Path)):  # 如果是str或Path的实例
        zip_paths = [zip_paths]
    
    extract_dir = Path(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    
    for zip_path in zip_paths:
        zip_path = Path(zip_path)
        if not zip_path.exists():
            logger.warning(f"ZIP文件不存在: {zip_path}")
            continue
            
        logger.info(f"正在解压: {zip_path}")
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
            
        logger.info(f"解压完成: {zip_path} -> {extract_dir}")

def organize_medical_images(source_dir, target_dir):
    """
    整理医学图像，按照类别组织文件夹结构
    
    Args:
        source_dir: 源目录（包含所有图像）
        target_dir: 目标目录
    """
    source_dir = Path(source_dir)
    target_dir = Path(target_dir)
    
    # 创建类别文件夹
    normal_dir = target_dir / 'normal'
    disease_dir = target_dir / 'disease'
    
    normal_dir.mkdir(parents=True, exist_ok=True)
    disease_dir.mkdir(parents=True, exist_ok=True)
    
    moved_files = {'normal': 0, 'disease': 0, 'unknown': 0}
    
    # 遍历源目录中的所有图像文件
    for file_path in source_dir.iterdir():
        if file_path.is_file() and file_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
            filename = file_path.name
            
            # 根据文件名前缀分类
            if filename.startswith('normal'):
                target_path = normal_dir / filename
                shutil.copy2(file_path, target_path)
                moved_files['normal'] += 1
                
            elif filename.startswith('disease'):
                target_path = disease_dir / filename
                shutil.copy2(file_path, target_path)
                moved_files['disease'] += 1
                
            else:
                logger.warning(f"未知类别文件: {filename}")
                moved_files['unknown'] += 1
    
    logger.info(f"文件整理完成:")
    logger.info(f"  正常图像: {moved_files['normal']}")
    logger.info(f"  患病图像: {moved_files['disease']}")
    logger.info(f"  未知类别: {moved_files['unknown']}")
    
    return moved_files

def analyze_image_properties(data_dir):
    """
    分析图像属性
    
    Args:
        data_dir: 图像目录
        
    Returns:
        dict: 包含图像统计信息的字典
    """
    data_dir = Path(data_dir)
    
    image_info = {
        'total_images': 0,
        'sizes': [],
        'file_sizes': [],  # KB
        'formats': {},
        'aspect_ratios': []
    }
    
    logger.info(f"分析图像属性: {data_dir}")
    
    for file_path in data_dir.rglob('*'):
        if file_path.is_file() and file_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
            try:
                # 获取文件大小
                file_size_kb = file_path.stat().st_size / 1024
                image_info['file_sizes'].append(file_size_kb)
                
                # 打开图像获取尺寸信息
                with Image.open(file_path) as img:
                    width, height = img.size
                    image_info['sizes'].append((width, height))
                    image_info['aspect_ratios'].append(width / height)
                    
                    # 统计格式
                    format_name = img.format or 'Unknown'
                    image_info['formats'][format_name] = image_info['formats'].get(format_name, 0) + 1
                
                image_info['total_images'] += 1
                
            except Exception as e:
                logger.warning(f"无法处理图像 {file_path}: {e}")
    
    # 计算统计信息
    if image_info['sizes']:
        sizes_array = np.array(image_info['sizes'])
        file_sizes_array = np.array(image_info['file_sizes'])
        aspect_ratios_array = np.array(image_info['aspect_ratios'])
        
        statistics = {
            'total_images': image_info['total_images'],
            'width_stats': {
                'min': int(sizes_array[:, 0].min()),
                'max': int(sizes_array[:, 0].max()),
                'mean': float(sizes_array[:, 0].mean()),
                'std': float(sizes_array[:, 0].std())
            },
            'height_stats': {
                'min': int(sizes_array[:, 1].min()),
                'max': int(sizes_array[:, 1].max()),
                'mean': float(sizes_array[:, 1].mean()),
                'std': float(sizes_array[:, 1].std())
            },
            'file_size_stats': {
                'min_kb': float(file_sizes_array.min()),
                'max_kb': float(file_sizes_array.max()),
                'mean_kb': float(file_sizes_array.mean()),
                'std_kb': float(file_sizes_array.std())
            },
            'aspect_ratio_stats': {
                'min': float(aspect_ratios_array.min()),
                'max': float(aspect_ratios_array.max()),
                'mean': float(aspect_ratios_array.mean()),
                'std': float(aspect_ratios_array.std())
            },
            'formats': image_info['formats']
        }
        
        # 打印统计信息
        logger.info(f"图像分析结果:")
        logger.info(f"  总图像数: {statistics['total_images']}")
        logger.info(f"  宽度范围: {statistics['width_stats']['min']} - {statistics['width_stats']['max']}")
        logger.info(f"  高度范围: {statistics['height_stats']['min']} - {statistics['height_stats']['max']}")
        logger.info(f"  文件大小范围: {statistics['file_size_stats']['min_kb']:.1f} - {statistics['file_size_stats']['max_kb']:.1f} KB")
        logger.info(f"  平均文件大小: {statistics['file_size_stats']['mean_kb']:.1f} KB")
        logger.info(f"  图像格式: {statistics['formats']}")
        
        return statistics
    
    return None

def create_data_splits(data_dir, splits_dir, val_split=0.2, test_split=0.0, random_state=42):
    """
    创建数据集划分
    
    Args:
        data_dir: 数据目录
        splits_dir: 划分文件保存目录
        val_split: 验证集比例
        test_split: 测试集比例（如果原本就有测试集则为0）
        random_state: 随机种子
    """
    data_dir = Path(data_dir)
    splits_dir = Path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    
    # 收集所有图像文件
    all_files = []
    labels = []
    
    for file_path in data_dir.iterdir():
        if file_path.is_file() and file_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
            filename = file_path.name
            
            if filename.startswith('normal'):
                all_files.append(filename)
                labels.append(0)  # 正常
            elif filename.startswith('disease'):
                all_files.append(filename)
                labels.append(1)  # 患病
    
    logger.info(f"共找到 {len(all_files)} 个图像文件")
    
    if test_split > 0:
        # 先分出测试集
        train_val_files, test_files, train_val_labels, test_labels = train_test_split(
            all_files, labels, test_size=test_split, 
            random_state=random_state, stratify=labels
        )
    else:
        train_val_files, train_val_labels = all_files, labels
        test_files, test_labels = [], []
    
    if val_split > 0:
        # 从训练+验证集中分出验证集
        train_files, val_files, train_labels, val_labels = train_test_split(
            train_val_files, train_val_labels, test_size=val_split,
            random_state=random_state, stratify=train_val_labels
        )
    else:
        train_files, train_labels = train_val_files, train_val_labels
        val_files, val_labels = [], []
    
    # 保存划分结果
    splits_info = {
        'train': {'files': train_files, 'labels': train_labels},
        'val': {'files': val_files, 'labels': val_labels},
        'test': {'files': test_files, 'labels': test_labels}
    }
    
    for split_name, split_data in splits_info.items():
        if split_data['files']:
            # 保存文件列表
            list_file = splits_dir / f"{split_name}_list.txt"
            with open(list_file, 'w') as f:
                for filename in split_data['files']:
                    f.write(f"{filename}\n")
            
            # 统计信息
            normal_count = split_data['labels'].count(0)
            disease_count = split_data['labels'].count(1)
            
            logger.info(f"{split_name}集: {len(split_data['files'])} 个文件")
            logger.info(f"  正常: {normal_count}, 患病: {disease_count}")
    
    # 保存完整的划分信息
    split_info_file = splits_dir / "split_info.json"
    with open(split_info_file, 'w') as f:
        json.dump({
            'total_files': len(all_files),
            'train_files': len(train_files),
            'val_files': len(val_files),
            'test_files': len(test_files),
            'val_split': val_split,
            'test_split': test_split,
            'random_state': random_state
        }, f, indent=2)
    
    logger.info(f"数据划分信息已保存到: {splits_dir}")
    
    return splits_info
