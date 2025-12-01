"""
损失函数定义
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import logging

logger = logging.getLogger(__name__)

class WeightedCrossEntropyLoss(nn.Module):
    """加权交叉熵损失"""
    
    def __init__(self, class_weights=None, label_smoothing=0.0):
        super(WeightedCrossEntropyLoss, self).__init__()
        
        if class_weights is not None:
            self.register_buffer('class_weights', torch.FloatTensor(class_weights))
        else:
            self.class_weights = None
        
        self.label_smoothing = label_smoothing
        
        logger.info(f"创建加权交叉熵损失, 权重: {class_weights}, 标签平滑: {label_smoothing}")
    
    def forward(self, inputs, targets):
        if self.label_smoothing > 0:
            return self._smooth_cross_entropy(inputs, targets)
        else:
            return F.cross_entropy(inputs, targets, weight=self.class_weights)
    
    def _smooth_cross_entropy(self, inputs, targets):
        """标签平滑交叉熵"""
        num_classes = inputs.size(1)
        
        # 创建平滑标签
        smooth_targets = torch.zeros_like(inputs)
        smooth_targets.fill_(self.label_smoothing / (num_classes - 1))
        smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
        
        # 计算损失
        log_probs = F.log_softmax(inputs, dim=1)
        loss = -torch.sum(smooth_targets * log_probs, dim=1)
        
        # 应用类别权重
        if self.class_weights is not None:
            weight = self.class_weights[targets]
            loss = loss * weight
        
        return loss.mean()

class FocalLoss(nn.Module):
    """Focal Loss，用于处理类别不平衡"""
    
    def __init__(self, alpha=1.0, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
        logger.info(f"创建Focal Loss, alpha: {alpha}, gamma: {gamma}")
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class LabelSmoothingLoss(nn.Module):
    """标签平滑损失"""
    
    def __init__(self, num_classes, smoothing=0.1):
        super(LabelSmoothingLoss, self).__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
        
        logger.info(f"创建标签平滑损失, 类别数: {num_classes}, 平滑: {smoothing}")
    
    def forward(self, inputs, targets):
        log_probs = F.log_softmax(inputs, dim=1)
        
        # 创建平滑标签
        true_dist = torch.zeros_like(log_probs)
        true_dist.fill_(self.smoothing / (self.num_classes - 1))
        true_dist.scatter_(1, targets.data.unsqueeze(1), self.confidence)
        
        return torch.mean(torch.sum(-true_dist * log_probs, dim=1))

class SupConLoss(nn.Module):
    """监督对比学习损失"""
    
    def __init__(self, temperature=0.07, contrast_mode='all', base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature
        
        logger.info(f"创建监督对比损失, 温度: {temperature}")
    
    def forward(self, features, labels=None, mask=None):
        """
        Args:
            features: 隐藏层特征 [bsz, n_views, ...]
            labels: 真实标签 [bsz].
            mask: 对比掩码 [bsz, bsz], 如果为None则使用标签创建掩码
        """
        device = features.device
        
        if len(features.shape) < 3:
            raise ValueError('`features` 需要至少3维 [bsz, n_views, ...]')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)
        
        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('不能同时指定 `labels` 和 `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('标签数量和批次大小不匹配')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)
        
        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError(f'未知对比模式: {self.contrast_mode}')
        
        # 计算logits
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)
        
        # 为了数值稳定性
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        
        # 重复标签
        mask = mask.repeat(anchor_count, contrast_count)
        # 掩码对角线
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask
        
        # 计算log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))
        
        # 计算平均log-likelihood
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)
        
        # 损失
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()
        
        return loss

class CombinedLoss(nn.Module):
    """组合损失函数"""
    
    def __init__(self, losses, weights=None):
        """
        Args:
            losses: 损失函数字典 {'name': loss_function}
            weights: 权重字典 {'name': weight}
        """
        super(CombinedLoss, self).__init__()
        
        self.losses = nn.ModuleDict(losses)
        self.weights = weights or {name: 1.0 for name in losses.keys()}
        
        logger.info(f"创建组合损失: {list(losses.keys())}, 权重: {self.weights}")
    
    def forward(self, inputs, targets, **kwargs):
        total_loss = 0
        loss_dict = {}
        
        for name, loss_fn in self.losses.items():
            loss_value = loss_fn(inputs, targets, **kwargs)
            weighted_loss = self.weights[name] * loss_value
            
            total_loss += weighted_loss
            loss_dict[name] = loss_value.item()
        
        loss_dict['total'] = total_loss.item()
        
        return total_loss, loss_dict

def create_loss_function(config):
    """
    根据配置创建损失函数
    
    Args:
        config: 配置字典
        
    Returns:
        loss_fn: 损失函数
    """
    loss_config = config.get('loss', {})
    loss_type = loss_config.get('type', 'ce')
    
    if loss_type == 'ce':
        loss_fn = nn.CrossEntropyLoss()
        
    elif loss_type == 'weighted_ce':
        # 需要先计算类别权重
        loss_fn = WeightedCrossEntropyLoss(
            label_smoothing=loss_config.get('label_smoothing', 0.0)
        )
        
    elif loss_type == 'focal':
        loss_fn = FocalLoss(
            alpha=loss_config.get('focal_alpha', 1.0),
            gamma=loss_config.get('focal_gamma', 2.0)
        )
        
    elif loss_type == 'label_smoothing':
        loss_fn = LabelSmoothingLoss(
            num_classes=config['model']['num_classes'],
            smoothing=loss_config.get('label_smoothing', 0.1)
        )
        
    else:
        raise ValueError(f"不支持的损失函数类型: {loss_type}")
    
    logger.info(f"创建损失函数: {loss_type}")
    
    return loss_fn
