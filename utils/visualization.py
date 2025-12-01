"""
可视化工具
"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import torch
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.metrics import precision_recall_curve
import logging

logger = logging.getLogger(__name__)

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

class Visualizer:
    """可视化工具类"""
    
    def __init__(self, save_dir=None):
        self.save_dir = Path(save_dir) if save_dir else None
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)
    
    def plot_training_curves(self, train_losses, val_losses, train_accs, val_accs, 
                           save_name='training_curves.png'):
        """绘制训练曲线"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # 损失曲线
        epochs = range(1, len(train_losses) + 1)
        ax1.plot(epochs, train_losses, 'b-', label='训练损失', linewidth=2)
        ax1.plot(epochs, val_losses, 'r-', label='验证损失', linewidth=2)
        ax1.set_title('训练和验证损失', fontsize=14, fontweight='bold')
        ax1.set_xlabel('轮次')
        ax1.set_ylabel('损失值')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 准确率曲线
        ax2.plot(epochs, train_accs, 'b-', label='训练准确率', linewidth=2)
        ax2.plot(epochs, val_accs, 'r-', label='验证准确率', linewidth=2)
        ax2.set_title('训练和验证准确率', fontsize=14, fontweight='bold')
        ax2.set_xlabel('轮次')
        ax2.set_ylabel('准确率')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if self.save_dir:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"训练曲线已保存到: {save_path}")
        
        plt.show()
        return fig
    
    def plot_confusion_matrix(self, y_true, y_pred, class_names=None, 
                            save_name='confusion_matrix.png'):
        """绘制混淆矩阵"""
        if class_names is None:
            class_names = ['正常', '患病']
        
        cm = confusion_matrix(y_true, y_pred)
        
        # 计算百分比
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm_percent, annot=True, fmt='.2%', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names,
                   cbar_kws={'label': '百分比'})
        
        plt.title('混淆矩阵', fontsize=16, fontweight='bold')
        plt.xlabel('预测类别')
        plt.ylabel('真实类别')
        
        # 在每个格子中添加实际数量
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j+0.5, i+0.75, f'({cm[i,j]})', 
                        ha='center', va='center', fontsize=10)
        
        plt.tight_layout()
        
        if self.save_dir:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"混淆矩阵已保存到: {save_path}")
        
        plt.show()
        return plt.gcf()
    
    def plot_roc_curve(self, y_true, y_scores, save_name='roc_curve.png'):
        """绘制ROC曲线"""
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC曲线 (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='随机分类器')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('假阳性率')
        plt.ylabel('真阳性率')
        plt.title('ROC曲线', fontsize=16, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        if self.save_dir:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC曲线已保存到: {save_path}")
        
        plt.show()
        return plt.gcf()
    
    def plot_precision_recall_curve(self, y_true, y_scores, save_name='pr_curve.png'):
        """绘制精确率-召回率曲线"""
        precision, recall, _ = precision_recall_curve(y_true, y_scores)
        pr_auc = auc(recall, precision)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2,
                label=f'PR曲线 (AUC = {pr_auc:.3f})')
        
        # 计算基线（随机分类器）
        baseline = np.sum(y_true) / len(y_true)
        plt.axhline(y=baseline, color='red', linestyle='--', 
                   label=f'基线 ({baseline:.3f})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('召回率')
        plt.ylabel('精确率')
        plt.title('精确率-召回率曲线', fontsize=16, fontweight='bold')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        
        if self.save_dir:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"PR曲线已保存到: {save_path}")
        
        plt.show()
        return plt.gcf()
    
    def plot_sample_images(self, dataset, indices=None, num_samples=8, 
                          save_name='sample_images.png'):
        """显示样本图像"""
        if indices is None:
            indices = np.random.choice(len(dataset), num_samples, replace=False)
        
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.flatten()
        
        class_names = ['正常', '患病']
        
        for i, idx in enumerate(indices[:num_samples]):
            image, label = dataset[idx]
            
            # 反归一化显示
            if isinstance(image, torch.Tensor):
                image = image.numpy()
            
            # 如果是归一化的图像，需要反归一化
            if image.min() < 0:  # 可能是归一化后的图像
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                image = image * std.reshape(3, 1, 1) + mean.reshape(3, 1, 1)
                image = np.clip(image, 0, 1)
            
            # 转换为HWC格式
            if image.shape[0] == 3:
                image = image.transpose(1, 2, 0)
            
            axes[i].imshow(image)
            axes[i].set_title(f'{class_names[label]}', fontsize=12)
            axes[i].axis('off')
        
        plt.tight_layout()
        
        if self.save_dir:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"样本图像已保存到: {save_path}")
        
        plt.show()
        return fig
