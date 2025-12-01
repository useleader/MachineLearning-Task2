"""
模型工厂函数
"""
import torch
import torch.nn as nn
from models.backbone import BackboneFactory
from models.classifier import MedicalClassifier, MultiScaleClassifier, EnsembleClassifier
import logging

logger = logging.getLogger(__name__)

class MedicalImageModel(nn.Module):
    """完整的医学图像分类模型"""
    
    def __init__(self, config):
        super(MedicalImageModel, self).__init__()
        
        self.config = config
        
        # 创建主干网络
        self.backbone, self.feature_dim = BackboneFactory.create_backbone(
            backbone_name=config['model']['backbone'],
            pretrained=config['model']['pretrained'],
            freeze_backbone=config['model'].get('freeze_backbone', False)
        )
        
        # 创建分类器
        self.classifier = MedicalClassifier(
            feature_dim=self.feature_dim,
            num_classes=config['model']['num_classes'],
            dropout_rate=config['model']['dropout_rate'],
            hidden_dims=config['model'].get('hidden_dims', None),
            use_attention=config['model'].get('use_attention', False)
        )
        
        logger.info(f"创建完整模型: {config['model']['backbone']}")
    
    def forward(self, x):
        # 特征提取
        features = self.backbone(x)
        
        # 展平特征（如果需要）
        if len(features.shape) > 2:
            features = features.view(features.size(0), -1)
        
        # 分类
        logits = self.classifier(features)
        
        return logits
    
    def extract_features(self, x):
        """提取特征"""
        features = self.backbone(x)
        if len(features.shape) > 2:
            features = features.view(features.size(0), -1)
        return features

class ModelFactory:
    """模型工厂类"""
    
    @staticmethod
    def create_model(config):
        """
        根据配置创建模型
        
        Args:
            config: 配置字典
            
        Returns:
            model: 创建的模型
        """
        model_type = config['model'].get('type', 'standard')
        
        if model_type == 'standard':
            model = MedicalImageModel(config)
        elif model_type == 'multiscale':
            model = ModelFactory._create_multiscale_model(config)
        elif model_type == 'ensemble':
            model = ModelFactory._create_ensemble_model(config)
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")
        
        # 模型参数统计
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        logger.info(f"模型参数统计:")
        logger.info(f"  总参数数: {total_params:,}")
        logger.info(f"  可训练参数数: {trainable_params:,}")
        logger.info(f"  冻结参数数: {total_params - trainable_params:,}")
        
        return model
    
    @staticmethod
    def _create_multiscale_model(config):
        """创建多尺度模型"""
        class MultiScaleModel(nn.Module):
            def __init__(self, config):
                super(MultiScaleModel, self).__init__()
                
                scales = config['model'].get('scales', [224, 256, 288])
                self.scales = scales
                
                # 为每个尺度创建主干网络
                self.backbones = nn.ModuleList()
                feature_dims = []
                
                for scale in scales:
                    backbone, feature_dim = BackboneFactory.create_backbone(
                        backbone_name=config['model']['backbone'],
                        pretrained=config['model']['pretrained'],
                        freeze_backbone=config['model'].get('freeze_backbone', False)
                    )
                    self.backbones.append(backbone)
                    feature_dims.append(feature_dim)
                
                # 多尺度分类器
                self.classifier = MultiScaleClassifier(
                    feature_dims=feature_dims,
                    num_classes=config['model']['num_classes'],
                    dropout_rate=config['model']['dropout_rate']
                )
            
            def forward(self, x):
                # 为每个尺度调整输入大小并提取特征
                features_list = []
                
                for i, (backbone, scale) in enumerate(zip(self.backbones, self.scales)):
                    # 调整输入尺寸
                    if x.size(-1) != scale:
                        scaled_x = F.interpolate(x, size=(scale, scale), mode='bilinear', align_corners=False)
                    else:
                        scaled_x = x
                    
                    # 提取特征
                    features = backbone(scaled_x)
                    if len(features.shape) > 2:
                        features = features.view(features.size(0), -1)
                    features_list.append(features)
                
                # 多尺度分类
                outputs = self.classifier(features_list)
                return outputs['fusion']  # 返回融合结果
        
        return MultiScaleModel(config)
    
    @staticmethod
    def _create_ensemble_model(config):
        """创建集成模型"""
        ensemble_configs = config['model'].get('ensemble_configs', [])
        if not ensemble_configs:
            raise ValueError("集成模型需要指定ensemble_configs")
        
        classifiers = []
        for ensemble_config in ensemble_configs:
            # 为每个配置创建单独的模型
            single_config = config.copy()
            single_config['model'].update(ensemble_config)
            single_model = MedicalImageModel(single_config)
            classifiers.append(single_model)
        
        fusion_method = config['model'].get('fusion_method', 'voting')
        ensemble_model = EnsembleClassifier(classifiers, fusion_method)
        
        return ensemble_model
    
    @staticmethod
    def load_model(model_path, config, device='cpu'):
        """
        加载模型
        
        Args:
            model_path: 模型路径
            config: 配置
            device: 设备
            
        Returns:
            model: 加载的模型
        """
        model = ModelFactory.create_model(config)
        
        checkpoint = torch.load(model_path, map_location=device)
        
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        logger.info(f"成功加载模型: {model_path}")
        
        return model
    
    @staticmethod
    def save_model(model, save_path, optimizer=None, scheduler=None, 
                   epoch=None, best_metric=None, config=None):
        """
        保存模型
        
        Args:
            model: 模型
            save_path: 保存路径
            optimizer: 优化器
            scheduler: 学习率调度器
            epoch: 当前轮数
            best_metric: 最佳指标
            config: 配置
        """
        checkpoint = {
            'model_state_dict': model.state_dict(),
        }
        
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        
        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()
        
        if epoch is not None:
            checkpoint['epoch'] = epoch
        
        if best_metric is not None:
            checkpoint['best_metric'] = best_metric
        
        if config is not None:
            checkpoint['config'] = config
        
        torch.save(checkpoint, save_path)
        logger.info(f"模型已保存到: {save_path}")
    
    @staticmethod
    def count_parameters(model):
        """统计模型参数"""
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        return {
            'total': total,
            'trainable': trainable,
            'frozen': total - trainable
        }
