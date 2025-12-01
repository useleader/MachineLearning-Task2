"""
医学图像数据集类
"""
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
import numpy as np
from pathlib import Path
import logging
from typing import List, Tuple, Optional
import pandas as pd

logger = logging.getLogger(__name__)

class MedicalImageDataset(Dataset):
    """医学图像数据集"""
    
    def __init__(self, 
                 data_dir: str,
                 transform=None,
                 class_to_idx: Optional[dict] = None,
                 extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png')):
        """
        Args:
            data_dir: 数据目录路径
            transform: 图像变换
            class_to_idx: 类别到索引的映射
            extensions: 支持的图像格式
        """
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.extensions = extensions
        
        # 存储图像路径和标签
        self.samples = []
        self.classes = ['normal', 'disease']  # 正常, 患病
        self.class_to_idx = class_to_idx or {'normal': 0, 'disease': 1}
        
        logger.info(f"正在加载数据集: {data_dir}")
        self._load_samples()
        
        # 统计信息
        self._compute_statistics()
        
    def _load_samples(self):
        """加载所有样本"""
        valid_extensions = self.extensions
        
        for file_path in self.data_dir.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in valid_extensions:
                filename = file_path.name
                
                # 根据文件名前缀确定标签
                if filename.startswith('normal'):
                    label = self.class_to_idx['normal']
                elif filename.startswith('disease'):
                    label = self.class_to_idx['disease']
                else:
                    logger.warning(f"未知标签的文件: {filename}")
                    continue
                
                self.samples.append((str(file_path), label))
        
        logger.info(f"成功加载 {len(self.samples)} 个样本")
        
    def _compute_statistics(self):
        """计算数据集统计信息"""
        labels = [sample[1] for sample in self.samples]
        
        self.num_samples = len(self.samples)
        self.num_normal = labels.count(0)
        self.num_disease = labels.count(1)
        
        logger.info(f"数据集统计:")
        logger.info(f"  总样本数: {self.num_samples}")
        logger.info(f"  正常样本: {self.num_normal} ({self.num_normal/self.num_samples:.3f})")
        logger.info(f"  患病样本: {self.num_disease} ({self.num_disease/self.num_samples:.3f})")
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """获取单个样本"""
        img_path, label = self.samples[idx]
        
        # 读取图像
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            logger.error(f"读取图像失败 {img_path}: {e}")
            # 返回黑色图像作为fallback
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_class_weights(self):
        """计算类别权重"""
        if self.num_normal == 0 or self.num_disease == 0:
            return [1.0, 1.0]
        
        total = self.num_samples
        weight_normal = total / (2 * self.num_normal)
        weight_disease = total / (2 * self.num_disease)
        
        weights = [weight_normal, weight_disease]
        logger.info(f"类别权重: 正常={weights[0]:.3f}, 患病={weights[1]:.3f}")
        
        return weights
    
    def get_sample_weights(self):
        """获取样本权重，用于WeightedRandomSampler"""
        class_weights = self.get_class_weights()
        sample_weights = []
        
        for _, label in self.samples:
            sample_weights.append(class_weights[label])
            
        return torch.FloatTensor(sample_weights)
    
    def save_split_info(self, save_path: str):
        """保存数据集划分信息"""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 创建DataFrame保存信息
        data = []
        for img_path, label in self.samples:
            filename = Path(img_path).name
            class_name = self.classes[label]
            data.append({
                'filename': filename,
                'path': img_path,
                'label': label,
                'class_name': class_name
            })
        
        df = pd.DataFrame(data)
        df.to_csv(save_path, index=False)
        logger.info(f"数据集信息已保存到: {save_path}")

class MedicalImageDataModule:
    """数据模块，管理训练、验证、测试数据集"""
    
    def __init__(self, config):
        self.config = config
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        
    def setup(self, train_transform=None, val_transform=None):
        """设置数据集"""
        from datasets.transforms import MedicalImageTransforms
        
        # 默认变换
        if train_transform is None:
            train_transform = MedicalImageTransforms.get_train_transforms(
                image_size=self.config['data']['image_size']
            )
        if val_transform is None:
            val_transform = MedicalImageTransforms.get_val_transforms(
                image_size=self.config['data']['image_size']
            )
        
        # 训练集
        train_dir = self.config['data']['train_dir']
        if os.path.exists(train_dir):
            self.train_dataset = MedicalImageDataset(
                train_dir, transform=train_transform
            )
        
        # 测试集
        test_dir = self.config['data']['test_dir']
        if os.path.exists(test_dir):
            self.test_dataset = MedicalImageDataset(
                test_dir, transform=val_transform
            )
        
        logger.info("数据模块设置完成")
    
    def get_train_dataloader(self, use_weighted_sampling=True):
        """获取训练数据加载器"""
        if self.train_dataset is None:
            raise ValueError("训练数据集未设置")
        
        sampler = None
        shuffle = True
        
        if use_weighted_sampling:
            sample_weights = self.train_dataset.get_sample_weights()
            sampler = torch.utils.data.WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True
            )
            shuffle = False  # 使用sampler时不能shuffle
        
        dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.config['data']['batch_size'],
            shuffle=shuffle,
            sampler=sampler,
            num_workers=self.config['data']['num_workers'],
            pin_memory=torch.cuda.is_available(),
            drop_last=True
        )
        
        return dataloader
    
    def get_test_dataloader(self):
        """获取测试数据加载器"""
        if self.test_dataset is None:
            raise ValueError("测试数据集未设置")
        
        dataloader = DataLoader(
            self.test_dataset,
            batch_size=self.config['data']['batch_size'],
            shuffle=False,
            num_workers=self.config['data']['num_workers'],
            pin_memory=torch.cuda.is_available()
        )
        
        return dataloader
