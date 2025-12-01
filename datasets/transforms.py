"""
数据变换和预处理
"""
import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as F
import random
import numpy as np
from PIL import Image, ImageEnhance
import logging

logger = logging.getLogger(__name__)

class MedicalImageTransforms:
    """医学图像专用变换类"""
    
    @staticmethod
    def get_train_transforms(image_size=224, augmentation_strength='medium'):
        """
        获取训练时的数据变换
        
        Args:
            image_size: 目标图像尺寸
            augmentation_strength: 数据增强强度 ('light', 'medium', 'strong')
        """
        
        if augmentation_strength == 'light':
            transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.3),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
            
        elif augmentation_strength == 'medium':
            transform = transforms.Compose([
                transforms.Resize((int(image_size * 1.1), int(image_size * 1.1))),
                transforms.RandomCrop((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, 
                                     saturation=0.15, hue=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
            
        elif augmentation_strength == 'strong':
            transform = transforms.Compose([
                transforms.Resize((int(image_size * 1.2), int(image_size * 1.2))),
                transforms.RandomCrop((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.2),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, 
                                     saturation=0.2, hue=0.15),
                transforms.RandomApply([
                    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))
                ], p=0.3),
                MedicalAugmentation(),  # 自定义医学图像增强
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
        else:
            raise ValueError(f"不支持的增强强度: {augmentation_strength}")
            
        logger.info(f"创建训练变换，增强强度: {augmentation_strength}")
        return transform
    
    @staticmethod
    def get_val_transforms(image_size=224):
        """获取验证/测试时的数据变换"""
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        logger.info("创建验证变换")
        return transform
    
    @staticmethod
    def get_tta_transforms(image_size=224, num_augments=5):
        """
        获取测试时增强(TTA)变换
        
        Args:
            image_size: 图像尺寸
            num_augments: 增强数量
        """
        base_transforms = []
        
        # 原始图像
        base_transforms.append(
            transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
        )
        
        # 水平翻转
        if num_augments > 1:
            base_transforms.append(
                transforms.Compose([
                    transforms.Resize((image_size, image_size)),
                    transforms.RandomHorizontalFlip(p=1.0),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                       std=[0.229, 0.224, 0.225])
                ])
            )
        
        # 轻微旋转
        if num_augments > 2:
            for angle in [5, -5]:
                if len(base_transforms) < num_augments:
                    base_transforms.append(
                        transforms.Compose([
                            transforms.Resize((image_size, image_size)),
                            transforms.RandomRotation(degrees=(angle, angle)),
                            transforms.ToTensor(),
                            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                               std=[0.229, 0.224, 0.225])
                        ])
                    )
        
        # 多尺度
        if num_augments > 4:
            base_transforms.append(
                transforms.Compose([
                    transforms.Resize((int(image_size * 1.1), int(image_size * 1.1))),
                    transforms.CenterCrop((image_size, image_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                       std=[0.229, 0.224, 0.225])
                ])
            )
        
        logger.info(f"创建TTA变换，共{len(base_transforms)}个增强")
        return base_transforms

class MedicalAugmentation:
    """医学图像专用增强"""
    
    def __init__(self):
        self.brightness_factor_range = (0.8, 1.2)
        self.contrast_factor_range = (0.8, 1.2)
    
    def __call__(self, image):
        """应用医学图像增强"""
        if random.random() < 0.5:
            # 亮度调整
            brightness_factor = random.uniform(*self.brightness_factor_range)
            enhancer = ImageEnhance.Brightness(image)
            image = enhancer.enhance(brightness_factor)
        
        if random.random() < 0.5:
            # 对比度调整
            contrast_factor = random.uniform(*self.contrast_factor_range)
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(contrast_factor)
        
        return image

class ProgressiveResize:
    """渐进式图像尺寸调整"""
    
    def __init__(self, initial_size, final_size, total_epochs):
        self.initial_size = initial_size
        self.final_size = final_size
        self.total_epochs = total_epochs
        self.current_epoch = 0
    
    def update_epoch(self, epoch):
        self.current_epoch = epoch
    
    def get_current_size(self):
        if self.current_epoch >= self.total_epochs:
            return self.final_size
        
        # 线性插值计算当前尺寸
        progress = self.current_epoch / self.total_epochs
        current_size = int(self.initial_size + 
                          (self.final_size - self.initial_size) * progress)
        return current_size
    
    def get_transform(self, is_training=True):
        current_size = self.get_current_size()
        
        if is_training:
            return MedicalImageTransforms.get_train_transforms(current_size)
        else:
            return MedicalImageTransforms.get_val_transforms(current_size)
