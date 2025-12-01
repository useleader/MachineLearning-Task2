"""
分类器定义
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)

class MedicalClassifier(nn.Module):
    """医学图像分类器"""
    
    def __init__(self, feature_dim, num_classes=2, dropout_rate=0.5, 
                 hidden_dims=None, use_attention=False):
        """
        Args:
            feature_dim: 特征维度
            num_classes: 类别数量
            dropout_rate: Dropout比率
            hidden_dims: 隐藏层维度列表
            use_attention: 是否使用注意力机制
        """
        super(MedicalClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.use_attention = use_attention
        
        if hidden_dims is None:
            hidden_dims = []
        
        # 构建分类器层
        layers = []
        current_dim = feature_dim
        
        # 添加隐藏层
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(current_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate)
            ])
            current_dim = hidden_dim
        
        # 输出层
        layers.append(nn.Linear(current_dim, num_classes))
        
        self.classifier = nn.Sequential(*layers)
        
        # 注意力模块
        if use_attention:
            self.attention = AttentionModule(feature_dim)
        
        logger.info(f"创建分类器: 特征维度={feature_dim}, 类别数={num_classes}, "
                   f"隐藏层={hidden_dims}, 注意力={use_attention}")
    
    def forward(self, x):
        # 应用注意力
        if self.use_attention:
            x = self.attention(x)
        
        # 分类
        logits = self.classifier(x)
        return logits

class AttentionModule(nn.Module):
    """注意力模块"""
    
    def __init__(self, feature_dim, attention_dim=128):
        super(AttentionModule, self).__init__()
        
        self.attention_dim = attention_dim
        self.fc1 = nn.Linear(feature_dim, attention_dim)
        self.fc2 = nn.Linear(attention_dim, 1)
        self.tanh = nn.Tanh()
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self, x):
        # x shape: (batch_size, feature_dim)
        # 计算注意力权重
        attention_scores = self.fc2(self.tanh(self.fc1(x)))  # (batch_size, 1)
        attention_weights = self.softmax(attention_scores)   # (batch_size, 1)
        
        # 应用注意力权重
        attended_features = x * attention_weights
        
        return attended_features

class MultiScaleClassifier(nn.Module):
    """多尺度分类器"""
    
    def __init__(self, feature_dims, num_classes=2, dropout_rate=0.5):
        """
        Args:
            feature_dims: 多尺度特征维度列表
            num_classes: 类别数量
            dropout_rate: Dropout比率
        """
        super(MultiScaleClassifier, self).__init__()
        
        self.num_scales = len(feature_dims)
        
        # 为每个尺度创建分类器
        self.scale_classifiers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, dim // 2),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate),
                nn.Linear(dim // 2, num_classes)
            ) for dim in feature_dims
        ])
        
        # 融合层
        total_dim = sum(feature_dims)
        self.fusion_classifier = nn.Sequential(
            nn.Linear(total_dim, total_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(total_dim // 2, num_classes)
        )
        
        logger.info(f"创建多尺度分类器: 特征维度={feature_dims}")
    
    def forward(self, features_list):
        """
        Args:
            features_list: 多尺度特征列表
        """
        scale_logits = []
        
        # 每个尺度单独预测
        for i, features in enumerate(features_list):
            logits = self.scale_classifiers[i](features)
            scale_logits.append(logits)
        
        # 特征融合预测
        fused_features = torch.cat(features_list, dim=1)
        fusion_logits = self.fusion_classifier(fused_features)
        
        return {
            'fusion': fusion_logits,
            'scales': scale_logits
        }

class EnsembleClassifier(nn.Module):
    """集成分类器"""
    
    def __init__(self, classifiers, fusion_method='voting'):
        """
        Args:
            classifiers: 分类器列表
            fusion_method: 融合方法 ('voting', 'weighted', 'learned')
        """
        super(EnsembleClassifier, self).__init__()
        
        self.classifiers = nn.ModuleList(classifiers)
        self.fusion_method = fusion_method
        self.num_classifiers = len(classifiers)
        
        if fusion_method == 'weighted':
            # 学习权重
            self.weights = nn.Parameter(torch.ones(self.num_classifiers))
        elif fusion_method == 'learned':
            # 学习融合网络
            self.fusion_net = nn.Sequential(
                nn.Linear(self.num_classifiers * classifiers[0].num_classes, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, classifiers[0].num_classes)
            )
        
        logger.info(f"创建集成分类器: {self.num_classifiers}个分类器, 融合方法={fusion_method}")
    
    def forward(self, x):
        outputs = []
        
        # 获取所有分类器的输出
        for classifier in self.classifiers:
            output = classifier(x)
            outputs.append(output)
        
        # 融合预测结果
        if self.fusion_method == 'voting':
            # 简单平均
            ensemble_output = torch.stack(outputs).mean(dim=0)
        elif self.fusion_method == 'weighted':
            # 加权平均
            weights = F.softmax(self.weights, dim=0)
            ensemble_output = torch.zeros_like(outputs[0])
            for i, output in enumerate(outputs):
                ensemble_output += weights[i] * output
        elif self.fusion_method == 'learned':
            # 学习融合
            concat_outputs = torch.cat(outputs, dim=1)
            ensemble_output = self.fusion_net(concat_outputs)
        
        return {
            'ensemble': ensemble_output,
            'individual': outputs
        }
