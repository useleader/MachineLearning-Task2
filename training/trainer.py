"""
训练器类
"""
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
import time
import numpy as np
from tqdm import tqdm
import logging

from training.optimizers import OptimizerFactory, SchedulerFactory, EarlyStopping, GradualUnfreezing
from training.losses import create_loss_function
# from scripts.evaluate import MetricsCalculator
from utils.visualization import Visualizer

logger = logging.getLogger(__name__)

class MedicalImageTrainer:
    """医学图像分类训练器"""
    
    def __init__(self, config, experiment_name):
        self.config = config
        self.experiment_name = experiment_name
        
        # 创建实验目录
        self.experiment_dir = Path(config['logging']['save_dir']) / experiment_name
        self.checkpoint_dir = self.experiment_dir / 'checkpoints'
        self.log_dir = self.experiment_dir / 'logs'
        self.visualization_dir = self.experiment_dir / 'visualizations'
        
        for dir_path in [self.checkpoint_dir, self.log_dir, self.visualization_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # 设置设备
        self.device = self._setup_device()
        
        # 初始化组件
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.criterion = None
        self.early_stopping = None
        self.gradual_unfreezing = None
        
        # 训练状态
        self.current_epoch = 0
        self.best_metric = 0.0
        self.train_losses = []
        self.val_losses = []
        self.train_metrics = []
        self.val_metrics = []
        
        # TensorBoard
        if config['logging'].get('tensorboard', True):
            self.writer = SummaryWriter(log_dir=self.log_dir)
        else:
            self.writer = None
        
        # 可视化器
        self.visualizer = Visualizer(save_dir=self.visualization_dir)
        
        # 评估器
        # self.metrics_calculator = MetricsCalculator()
        
        logger.info(f"创建训练器: {experiment_name}")
        logger.info(f"实验目录: {self.experiment_dir}")
        logger.info(f"使用设备: {self.device}")
    
    def _setup_device(self):
        """设置计算设备"""
        if self.config.get('device', {}).get('cuda', True) and torch.cuda.is_available():
            device = torch.device('cuda')
            
            # 多GPU设置
            if self.config.get('device', {}).get('multi_gpu', False) and torch.cuda.device_count() > 1:
                logger.info(f"使用 {torch.cuda.device_count()} 个GPU")
                self.use_multi_gpu = True
            else:
                self.use_multi_gpu = False
        else:
            device = torch.device('cpu')
            self.use_multi_gpu = False
        
        return device
    
    def setup(self, model, train_dataloader, val_dataloader=None):
        """
        设置训练组件
        
        Args:
            model: 模型
            train_dataloader: 训练数据加载器
            val_dataloader: 验证数据加载器
        """
        self.model = model.to(self.device)
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        
        # 多GPU处理
        if self.use_multi_gpu:
            self.model = nn.DataParallel(self.model)
        
        # 创建优化器
        self.optimizer = OptimizerFactory.create_optimizer(self.model, self.config)
        
        # 创建学习率调度器
        self.scheduler = SchedulerFactory.create_scheduler(self.optimizer, self.config)
        
        # 创建损失函数
        self.criterion = create_loss_function(self.config)
        
        # 如果是加权交叉熵，需要设置类别权重
        if hasattr(self.criterion, 'class_weights') and self.criterion.class_weights is None:
            if hasattr(train_dataloader.dataset, 'get_class_weights'):
                class_weights = train_dataloader.dataset.get_class_weights()
                self.criterion.class_weights = torch.FloatTensor(class_weights).to(self.device)
                logger.info(f"设置类别权重: {class_weights}")
        
        # 早停机制
        if self.config['training'].get('early_stopping_patience', 0) > 0:
            self.early_stopping = EarlyStopping(
                patience=self.config['training']['early_stopping_patience'],
                mode='max',  # 监控验证准确率
                restore_best_weights=True
            )
        
        # 渐进式解冻
        unfreeze_schedule = self.config['training'].get('unfreeze_schedule', {})
        if unfreeze_schedule:
            self.gradual_unfreezing = GradualUnfreezing(self.model, unfreeze_schedule)
        
        logger.info("训练器设置完成")
    
    def train(self):
        """开始训练"""
        logger.info("=" * 60)
        logger.info("开始训练")
        logger.info("=" * 60)
        
        total_epochs = self.config['training']['epochs']
        
        # 训练循环
        for epoch in range(1, total_epochs + 1):
            self.current_epoch = epoch
            
            logger.info(f"\n第 {epoch}/{total_epochs} 轮训练")
            logger.info("-" * 40)
            
            # 渐进式解冻
            if self.gradual_unfreezing:
                self.gradual_unfreezing.step(epoch)
            
            # 训练一个epoch
            train_loss, train_metrics = self._train_epoch()
            
            # 验证
            val_loss, val_metrics = None, None
            if self.val_dataloader:
                val_loss, val_metrics = self._validate_epoch()
            
            # 更新学习率
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                if val_metrics:
                    self.scheduler.step(val_metrics['accuracy'])
                else:
                    self.scheduler.step(train_metrics['accuracy'])
            else:
                self.scheduler.step()
            
            # 记录结果
            self._record_epoch_results(train_loss, train_metrics, val_loss, val_metrics)
            
            # 保存检查点
            self._save_checkpoint(val_metrics['accuracy'] if val_metrics else train_metrics['accuracy'])
            
            # 早停检查
            if self.early_stopping:
                current_metric = val_metrics['accuracy'] if val_metrics else train_metrics['accuracy']
                if self.early_stopping(current_metric, self.model):
                    logger.info("触发早停，停止训练")
                    break
        
        # 训练完成
        self._training_finished()
    
    def _train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        # 梯度裁剪阈值
        clip_grad_norm = self.config['training'].get('gradient_clip_norm', None)
        
        progress_bar = tqdm(self.train_dataloader, desc=f"训练第{self.current_epoch}轮")
        
        for batch_idx, (images, targets) in enumerate(progress_bar):
            images, targets = images.to(self.device), targets.to(self.device)
            
            # 前向传播
            outputs = self.model(images)
            loss = self.criterion(outputs, targets)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪
            if clip_grad_norm:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip_grad_norm)
            
            self.optimizer.step()
            
            # 统计
            total_loss += loss.item()
            predictions = torch.argmax(outputs, dim=1)
            all_predictions.extend(predictions.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            
            # 更新进度条
            if batch_idx % 10 == 0:
                current_lr = self.optimizer.param_groups[0]['lr']
                progress_bar.set_postfix({
                    'Loss': f"{loss.item():.4f}",
                    'LR': f"{current_lr:.6f}"
                })
        
        # 计算平均损失和指标
        avg_loss = total_loss / len(self.train_dataloader)
        metrics = self.metrics_calculator.calculate_metrics(
            y_true=all_targets,
            y_pred=all_predictions,
            y_prob=None  # 训练时不计算概率相关指标以节省时间
        )
        
        logger.info(f"训练 - 损失: {avg_loss:.4f}, 准确率: {metrics['accuracy']:.4f}")
        
        return avg_loss, metrics
    
    def _validate_epoch(self):
        """验证一个epoch"""
        self.model.eval()
        
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        all_probabilities = []
        
        with torch.no_grad():
            progress_bar = tqdm(self.val_dataloader, desc=f"验证第{self.current_epoch}轮")
            
            for images, targets in progress_bar:
                images, targets = images.to(self.device), targets.to(self.device)
                
                # 前向传播
                outputs = self.model(images)
                loss = self.criterion(outputs, targets)
                
                # 统计
                total_loss += loss.item()
                probabilities = torch.softmax(outputs, dim=1)
                predictions = torch.argmax(outputs, dim=1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
                
                # 更新进度条
                progress_bar.set_postfix({'Loss': f"{loss.item():.4f}"})
        
        # 计算平均损失和指标
        avg_loss = total_loss / len(self.val_dataloader)
        metrics = self.metrics_calculator.calculate_metrics(
            y_true=all_targets,
            y_pred=all_predictions,
            y_prob=np.array(all_probabilities)[:, 1] if len(all_probabilities[0]) == 2 else None
        )
        
        logger.info(f"验证 - 损失: {avg_loss:.4f}, 准确率: {metrics['accuracy']:.4f}, "
                   f"F1: {metrics.get('f1', 0):.4f}, AUC: {metrics.get('auc', 0):.4f}")
        
        return avg_loss, metrics
    
    def _record_epoch_results(self, train_loss, train_metrics, val_loss=None, val_metrics=None):
        """记录epoch结果"""
        # 保存到历史记录
        self.train_losses.append(train_loss)
        self.train_metrics.append(train_metrics)
        
        if val_loss is not None:
            self.val_losses.append(val_loss)
            self.val_metrics.append(val_metrics)
        
        # TensorBoard记录
        if self.writer:
            self.writer.add_scalar('Loss/Train', train_loss, self.current_epoch)
            self.writer.add_scalar('Accuracy/Train', train_metrics['accuracy'], self.current_epoch)
            self.writer.add_scalar('Learning_Rate', self.optimizer.param_groups[0]['lr'], self.current_epoch)
            
            if val_loss is not None:
                self.writer.add_scalar('Loss/Val', val_loss, self.current_epoch)
                self.writer.add_scalar('Accuracy/Val', val_metrics['accuracy'], self.current_epoch)
                
                # 记录其他验证指标
                for metric_name, metric_value in val_metrics.items():
                    if metric_name != 'accuracy' and isinstance(metric_value, (int, float)):
                        self.writer.add_scalar(f'Metrics/{metric_name}', metric_value, self.current_epoch)
    
    def _save_checkpoint(self, current_metric):
        """保存检查点"""
        is_best = current_metric > self.best_metric
        
        if is_best:
            self.best_metric = current_metric
        
        # 保存当前检查点
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_metric': self.best_metric,
            'config': self.config,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_metrics': self.train_metrics,
            'val_metrics': self.val_metrics
        }
        
        # 保存最新检查点
        latest_path = self.checkpoint_dir / 'latest.pth'
        torch.save(checkpoint, latest_path)
        
        # 保存最佳检查点
        if is_best:
            best_path = self.checkpoint_dir / 'best.pth'
            torch.save(checkpoint, best_path)
            logger.info(f"保存最佳模型，准确率: {current_metric:.4f}")
        
        # 定期保存检查点
        if self.current_epoch % 10 == 0:
            epoch_path = self.checkpoint_dir / f'epoch_{self.current_epoch}.pth'
            torch.save(checkpoint, epoch_path)
    
    def _training_finished(self):
        """训练完成后的处理"""
        logger.info("=" * 60)
        logger.info("训练完成！")
        logger.info(f"最佳验证准确率: {self.best_metric:.4f}")
        logger.info("=" * 60)
        
        # 绘制训练曲线
        if len(self.train_losses) > 1:
            train_accs = [m['accuracy'] for m in self.train_metrics]
            val_accs = [m['accuracy'] for m in self.val_metrics] if self.val_metrics else None
            
            self.visualizer.plot_training_curves(
                train_losses=self.train_losses,
                val_losses=self.val_losses or [],
                train_accs=train_accs,
                val_accs=val_accs or []
            )
        
        # 关闭TensorBoard
        if self.writer:
            self.writer.close()
        
        logger.info(f"训练结果已保存到: {self.experiment_dir}")
    
    def resume_training(self, checkpoint_path):
        """恢复训练"""
        logger.info(f"从检查点恢复训练: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.best_metric = checkpoint['best_metric']
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.train_metrics = checkpoint.get('train_metrics', [])
        self.val_metrics = checkpoint.get('val_metrics', [])
        
        logger.info(f"成功恢复到第{self.current_epoch}轮，最佳指标: {self.best_metric:.4f}")
