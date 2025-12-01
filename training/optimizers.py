"""
优化器和学习率调度器
"""
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau
import logging

logger = logging.getLogger(__name__)

class OptimizerFactory:
    """优化器工厂类"""
    
    @staticmethod
    def create_optimizer(model, config):
        """
        创建优化器
        
        Args:
            model: 模型
            config: 配置字典
            
        Returns:
            optimizer: 优化器
        """
        training_config = config.get('training', {})
        
        optimizer_type = training_config.get('optimizer', 'adam').lower()
        lr = training_config.get('learning_rate', 0.001)
        weight_decay = training_config.get('weight_decay', 1e-4)
        
        # 获取模型参数
        parameters = model.parameters()
        
        # 差分学习率设置
        if training_config.get('differential_lr', False):
            parameters = OptimizerFactory._get_differential_params(model, config)
        
        if optimizer_type == 'adam':
            optimizer = optim.Adam(
                parameters,
                lr=lr,
                weight_decay=weight_decay,
                betas=training_config.get('adam_betas', (0.9, 0.999))
            )
            
        elif optimizer_type == 'adamw':
            optimizer = optim.AdamW(
                parameters,
                lr=lr,
                weight_decay=weight_decay,
                betas=training_config.get('adam_betas', (0.9, 0.999))
            )
            
        elif optimizer_type == 'sgd':
            optimizer = optim.SGD(
                parameters,
                lr=lr,
                momentum=training_config.get('momentum', 0.9),
                weight_decay=weight_decay,
                nesterov=training_config.get('nesterov', True)
            )
            
        elif optimizer_type == 'rmsprop':
            optimizer = optim.RMSprop(
                parameters,
                lr=lr,
                weight_decay=weight_decay,
                alpha=training_config.get('rmsprop_alpha', 0.99)
            )
            
        else:
            raise ValueError(f"不支持的优化器类型: {optimizer_type}")
        
        logger.info(f"创建优化器: {optimizer_type}, 学习率: {lr}, 权重衰减: {weight_decay}")
        
        return optimizer
    
    @staticmethod
    def _get_differential_params(model, config):
        """获取差分学习率参数组"""
        backbone_lr = config['training'].get('backbone_lr', 0.0001)
        classifier_lr = config['training'].get('classifier_lr', 0.001)
        weight_decay = config['training'].get('weight_decay', 1e-4)
        
        # 分离backbone和classifier参数
        backbone_params = []
        classifier_params = []
        
        for name, param in model.named_parameters():
            if 'backbone' in name:
                backbone_params.append(param)
            else:
                classifier_params.append(param)
        
        param_groups = [
            {'params': backbone_params, 'lr': backbone_lr, 'weight_decay': weight_decay},
            {'params': classifier_params, 'lr': classifier_lr, 'weight_decay': weight_decay}
        ]
        
        logger.info(f"使用差分学习率: backbone_lr={backbone_lr}, classifier_lr={classifier_lr}")
        
        return param_groups

class SchedulerFactory:
    """学习率调度器工厂类"""
    
    @staticmethod
    def create_scheduler(optimizer, config):
        """
        创建学习率调度器
        
        Args:
            optimizer: 优化器
            config: 配置字典
            
        Returns:
            scheduler: 学习率调度器
        """
        training_config = config.get('training', {})
        scheduler_type = training_config.get('scheduler', 'cosine').lower()
        
        if scheduler_type == 'cosine':
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=training_config.get('epochs', 50),
                eta_min=training_config.get('min_lr', 1e-6)
            )
            
        elif scheduler_type == 'step':
            scheduler = StepLR(
                optimizer,
                step_size=training_config.get('step_size', 10),
                gamma=training_config.get('step_gamma', 0.1)
            )
            
        elif scheduler_type == 'plateau':
            scheduler = ReduceLROnPlateau(
                optimizer,
                mode='max',  # 监控验证准确率
                factor=training_config.get('plateau_factor', 0.5),
                patience=training_config.get('plateau_patience', 5),
                verbose=True
            )
            
        elif scheduler_type == 'multistep':
            milestones = training_config.get('milestones', [20, 35])
            scheduler = optim.lr_scheduler.MultiStepLR(
                optimizer,
                milestones=milestones,
                gamma=training_config.get('step_gamma', 0.1)
            )
            
        elif scheduler_type == 'warmup_cosine':
            scheduler = WarmupCosineScheduler(
                optimizer,
                warmup_epochs=training_config.get('warmup_epochs', 5),
                total_epochs=training_config.get('epochs', 50),
                eta_min=training_config.get('min_lr', 1e-6)
            )
            
        else:
            raise ValueError(f"不支持的调度器类型: {scheduler_type}")
        
        logger.info(f"创建学习率调度器: {scheduler_type}")
        
        return scheduler

class WarmupCosineScheduler:
    """带预热的余弦退火调度器"""
    
    def __init__(self, optimizer, warmup_epochs, total_epochs, eta_min=0):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.eta_min = eta_min
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        self.current_epoch = 0
        
    def step(self, epoch=None):
        if epoch is None:
            epoch = self.current_epoch + 1
        self.current_epoch = epoch
        
        if epoch <= self.warmup_epochs:
            # 预热阶段
            lr_scale = epoch / self.warmup_epochs
        else:
            # 余弦退火阶段
            cosine_epoch = epoch - self.warmup_epochs
            cosine_total = self.total_epochs - self.warmup_epochs
            lr_scale = self.eta_min + 0.5 * (1 - self.eta_min) * (
                1 + torch.cos(torch.pi * cosine_epoch / cosine_total)
            )
        
        for param_group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            param_group['lr'] = base_lr * lr_scale
    
    def get_last_lr(self):
        return [group['lr'] for group in self.optimizer.param_groups]
    
    def state_dict(self):
        return {
            'warmup_epochs': self.warmup_epochs,
            'total_epochs': self.total_epochs,
            'eta_min': self.eta_min,
            'base_lrs': self.base_lrs,
            'current_epoch': self.current_epoch
        }
    
    def load_state_dict(self, state_dict):
        self.__dict__.update(state_dict)

class GradualUnfreezing:
    """渐进式解冻"""
    
    def __init__(self, model, unfreeze_schedule):
        """
        Args:
            model: 模型
            unfreeze_schedule: 解冻计划 {epoch: layers_to_unfreeze}
        """
        self.model = model
        self.unfreeze_schedule = unfreeze_schedule
        
        logger.info(f"创建渐进式解冻计划: {unfreeze_schedule}")
    
    def step(self, epoch):
        """执行解冻步骤"""
        if epoch in self.unfreeze_schedule:
            layers_to_unfreeze = self.unfreeze_schedule[epoch]
            
            for layer_name in layers_to_unfreeze:
                self._unfreeze_layer(layer_name)
                logger.info(f"第{epoch}轮: 解冻层 {layer_name}")
    
    def _unfreeze_layer(self, layer_name):
        """解冻指定层"""
        for name, param in self.model.named_parameters():
            if layer_name in name:
                param.requires_grad = True

class EarlyStopping:
    """早停机制"""
    
    def __init__(self, patience=10, min_delta=0, restore_best_weights=True, mode='max'):
        """
        Args:
            patience: 耐心值
            min_delta: 最小改善值
            restore_best_weights: 是否恢复最佳权重
            mode: 监控模式 ('max' 或 'min')
        """
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.mode = mode
        
        self.best_score = None
        self.counter = 0
        self.best_weights = None
        self.should_stop = False
        
        logger.info(f"创建早停机制: 耐心值={patience}, 模式={mode}")
    
    def __call__(self, score, model):
        """检查是否应该早停"""
        if self.best_score is None:
            self.best_score = score
            if self.restore_best_weights:
                self.best_weights = model.state_dict().copy()
        elif self._is_better(score):
            self.best_score = score
            self.counter = 0
            if self.restore_best_weights:
                self.best_weights = model.state_dict().copy()
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                if self.restore_best_weights and self.best_weights is not None:
                    model.load_state_dict(self.best_weights)
                    logger.info("恢复最佳模型权重")
                logger.info(f"触发早停，最佳分数: {self.best_score}")
        
        return self.should_stop
    
    def _is_better(self, score):
        """判断分数是否更好"""
        if self.mode == 'max':
            return score > self.best_score + self.min_delta
        else:
            return score < self.best_score - self.min_delta
