"""
主干网络定义
"""
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet18_Weights, ResNet34_Weights, ResNet50_Weights
from torchvision.models import EfficientNet_B0_Weights, EfficientNet_B2_Weights
import logging

logger = logging.getLogger(__name__)

class BackboneFactory:
    """主干网络工厂类"""
    
    @staticmethod
    def create_backbone(backbone_name, pretrained=True, freeze_backbone=False):
        """
        创建主干网络
        
        Args:
            backbone_name: 主干网络名称
            pretrained: 是否使用预训练权重
            freeze_backbone: 是否冻结主干网络参数
            
        Returns:
            backbone: 主干网络
            feature_dim: 特征维度
        """
        backbone_name = backbone_name.lower()
        
        if backbone_name == 'resnet18':
            backbone, feature_dim = BackboneFactory._create_resnet18(pretrained)
        elif backbone_name == 'resnet34':
            backbone, feature_dim = BackboneFactory._create_resnet34(pretrained)
        elif backbone_name == 'resnet50':
            backbone, feature_dim = BackboneFactory._create_resnet50(pretrained)
        elif backbone_name == 'efficientnet_b0':
            backbone, feature_dim = BackboneFactory._create_efficientnet_b0(pretrained)
        elif backbone_name == 'efficientnet_b2':
            backbone, feature_dim = BackboneFactory._create_efficientnet_b2(pretrained)
        elif backbone_name == 'simple_cnn':
            backbone, feature_dim = BackboneFactory._create_simple_cnn()
        else:
            raise ValueError(f"不支持的主干网络: {backbone_name}")
        
        # 冻结参数
        if freeze_backbone:
            for param in backbone.parameters():
                param.requires_grad = False
            logger.info(f"已冻结主干网络参数")
        
        logger.info(f"创建主干网络: {backbone_name}, 特征维度: {feature_dim}, "
                   f"预训练: {pretrained}, 冻结: {freeze_backbone}")
        
        return backbone, feature_dim
    
    @staticmethod
    def _create_resnet18(pretrained=True):
        """创建ResNet18"""
        if pretrained:
            backbone = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        else:
            backbone = models.resnet18(weights=None)
        
        # 移除最后的全连接层
        backbone = nn.Sequential(*list(backbone.children())[:-1])
        feature_dim = 512
        
        return backbone, feature_dim
    
    @staticmethod
    def _create_resnet34(pretrained=True):
        """创建ResNet34"""
        if pretrained:
            backbone = models.resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
        else:
            backbone = models.resnet34(weights=None)
        
        # 移除最后的全连接层
        backbone = nn.Sequential(*list(backbone.children())[:-1])
        feature_dim = 512
        
        return backbone, feature_dim
    
    @staticmethod
    def _create_resnet50(pretrained=True):
        """创建ResNet50"""
        if pretrained:
            backbone = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        else:
            backbone = models.resnet50(weights=None)
        
        # 移除最后的全连接层
        backbone = nn.Sequential(*list(backbone.children())[:-1])
        feature_dim = 2048
        
        return backbone, feature_dim
    
    @staticmethod
    def _create_efficientnet_b0(pretrained=True):
        """创建EfficientNet-B0"""
        if pretrained:
            backbone = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        else:
            backbone = models.efficientnet_b0(weights=None)
        
        # 移除分类器
        backbone.classifier = nn.Identity()
        feature_dim = 1280
        
        return backbone, feature_dim
    
    @staticmethod
    def _create_efficientnet_b2(pretrained=True):
        """创建EfficientNet-B2"""
        if pretrained:
            backbone = models.efficientnet_b2(weights=EfficientNet_B2_Weights.IMAGENET1K_V1)
        else:
            backbone = models.efficientnet_b2(weights=None)
        
        # 移除分类器
        backbone.classifier = nn.Identity()
        feature_dim = 1408
        
        return backbone, feature_dim
    
    @staticmethod
    def _create_simple_cnn():
        """创建简单的CNN网络"""
        class SimpleCNN(nn.Module):
            def __init__(self):
                super(SimpleCNN, self).__init__()
                
                # 特征提取层
                self.features = nn.Sequential(
                    # 第一个卷积块
                    nn.Conv2d(3, 32, kernel_size=3, padding=1),
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2, 2),
                    
                    # 第二个卷积块
                    nn.Conv2d(32, 64, kernel_size=3, padding=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2, 2),
                    
                    # 第三个卷积块
                    nn.Conv2d(64, 128, kernel_size=3, padding=1),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2, 2),
                    
                    # 第四个卷积块
                    nn.Conv2d(128, 256, kernel_size=3, padding=1),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2, 2),
                    
                    # 全局平均池化
                    nn.AdaptiveAvgPool2d((1, 1))
                )
            
            def forward(self, x):
                x = self.features(x)
                x = x.view(x.size(0), -1)  # 展平
                return x
        
        backbone = SimpleCNN()
        feature_dim = 256
        
        return backbone, feature_dim

class FeatureExtractor(nn.Module):
    """特征提取器，支持多层特征提取"""
    
    def __init__(self, backbone_name, pretrained=True, extract_layers=None):
        super(FeatureExtractor, self).__init__()
        
        self.backbone_name = backbone_name
        self.extract_layers = extract_layers or ['final']
        
        if backbone_name.startswith('resnet'):
            self.model = self._create_resnet_extractor(backbone_name, pretrained)
        elif backbone_name.startswith('efficientnet'):
            self.model = self._create_efficientnet_extractor(backbone_name, pretrained)
        else:
            raise ValueError(f"不支持多层特征提取的网络: {backbone_name}")
    
    def _create_resnet_extractor(self, backbone_name, pretrained):
        """创建ResNet特征提取器"""
        backbone, _ = BackboneFactory.create_backbone(backbone_name, pretrained, False)
        
        if backbone_name == 'resnet18' or backbone_name == 'resnet34':
            if pretrained:
                if backbone_name == 'resnet18':
                    model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
                else:
                    model = models.resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
            else:
                if backbone_name == 'resnet18':
                    model = models.resnet18(weights=None)
                else:
                    model = models.resnet34(weights=None)
        else:
            raise ValueError(f"暂不支持 {backbone_name} 的多层特征提取")
        
        return model
    
    def _create_efficientnet_extractor(self, backbone_name, pretrained):
        """创建EfficientNet特征提取器"""
        if backbone_name == 'efficientnet_b0':
            if pretrained:
                model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
            else:
                model = models.efficientnet_b0(weights=None)
        else:
            raise ValueError(f"暂不支持 {backbone_name} 的多层特征提取")
        
        return model
    
    def forward(self, x):
        features = {}
        
        if self.backbone_name.startswith('resnet'):
            # ResNet前向传播
            x = self.model.conv1(x)
            x = self.model.bn1(x)
            x = self.model.relu(x)
            x = self.model.maxpool(x)
            
            x = self.model.layer1(x)
            if 'layer1' in self.extract_layers:
                features['layer1'] = x
            
            x = self.model.layer2(x)
            if 'layer2' in self.extract_layers:
                features['layer2'] = x
            
            x = self.model.layer3(x)
            if 'layer3' in self.extract_layers:
                features['layer3'] = x
            
            x = self.model.layer4(x)
            if 'layer4' in self.extract_layers:
                features['layer4'] = x
            
            if 'final' in self.extract_layers:
                x = self.model.avgpool(x)
                x = torch.flatten(x, 1)
                features['final'] = x
        
        elif self.backbone_name.startswith('efficientnet'):
            # EfficientNet前向传播
            x = self.model.features(x)
            if 'features' in self.extract_layers:
                features['features'] = x
            
            if 'final' in self.extract_layers:
                x = self.model.avgpool(x)
                x = torch.flatten(x, 1)
                features['final'] = x
        
        return features if len(features) > 1 else features.get('final', x)
