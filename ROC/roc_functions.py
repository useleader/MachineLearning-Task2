"""
ROC曲线分析和绘制功能
基于MATLAB脚本的Python实现
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from sklearn.metrics import confusion_matrix, classification_report
import logging
import os
from pathlib import Path
from typing import Dict, List, Tuple, Union, Optional
import json
import pickle

logger = logging.getLogger(__name__)

class ROCMetrics:
    """ROC相关指标计算类"""
    
    @staticmethod
    def calculate_metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, 
                                     threshold: float = 0.5) -> Dict[str, float]:
        """
        在指定阈值下计算各种指标
        
        Args:
            y_true: 真实标签 (0或1)
            y_prob: 预测概率
            threshold: 分类阈值
            
        Returns:
            包含各种指标的字典
        """
        # 预测标签
        y_pred = (y_prob >= threshold).astype(int)
        
        # 混淆矩阵
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        # 基本指标
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0  # 敏感性
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        # F-scores
        f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        f2_score = 5 * precision * recall / (4 * precision + recall) if (4 * precision + recall) > 0 else 0
        
        # True/False Positive Rates
        tpr = recall  # TPR = Sensitivity = Recall
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0  # FPR = 1 - Specificity
        
        metrics = {
            'threshold': threshold,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'sensitivity': recall,
            'specificity': specificity,
            'f1_score': f1_score,
            'f2_score': f2_score,
            'tpr': tpr,
            'fpr': fpr,
            'tp': int(tp),
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn)
        }
        
        return metrics
    
    @staticmethod
    def calculate_roc_data(y_true: np.ndarray, y_prob: np.ndarray, 
                          step_size: float = 0.001) -> Dict[str, np.ndarray]:
        """
        计算ROC曲线数据点
        
        Args:
            y_true: 真实标签
            y_prob: 预测概率
            step_size: 阈值步长
            
        Returns:
            包含FPR, TPR, 阈值的字典
        """
        # 使用sklearn的roc_curve函数
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        
        # 如果需要更细粒度的阈值，使用自定义计算
        if step_size < 0.01:
            custom_thresholds = np.arange(0, 1 + step_size, step_size)
            custom_fpr = []
            custom_tpr = []
            
            for threshold in custom_thresholds:
                metrics = ROCMetrics.calculate_metrics_at_threshold(y_true, y_prob, threshold)
                custom_fpr.append(metrics['fpr'])
                custom_tpr.append(metrics['tpr'])
            
            fpr = np.array(custom_fpr)
            tpr = np.array(custom_tpr)
            thresholds = custom_thresholds
        
        return {
            'fpr': fpr,
            'tpr': tpr,
            'thresholds': thresholds
        }
    
    @staticmethod
    def calculate_auc_manual(fpr: np.ndarray, tpr: np.ndarray) -> float:
        """
        手动计算AUC（使用梯形法则）
        
        Args:
            fpr: False Positive Rate数组
            tpr: True Positive Rate数组
            
        Returns:
            AUC值
        """
        # 确保数据是从0开始到1结束
        if fpr[0] != 0 or fpr[-1] != 1:
            # 添加端点
            fpr = np.concatenate([[0], fpr, [1]])
            tpr = np.concatenate([[0], tpr, [1]])
        
        # 使用梯形法则计算面积
        auc_value = 0
        for i in range(1, len(fpr)):
            width = fpr[i] - fpr[i-1]
            height = (tpr[i] + tpr[i-1]) / 2
            auc_value += width * height
        
        return auc_value

class ROCCurve:
    """ROC曲线绘制类"""
    
    def __init__(self, figsize: Tuple[int, int] = (8, 6), style: str = 'default'):
        """
        初始化ROC曲线绘制器
        
        Args:
            figsize: 图像大小
            style: 绘图风格
        """
        self.figsize = figsize
        self.style = style
        self._setup_style()
    
    def _setup_style(self):
        """设置绘图风格"""
        if self.style == 'seaborn':
            sns.set_style("whitegrid")
            plt.rcParams['figure.facecolor'] = 'white'
        elif self.style == 'publication':
            plt.rcParams.update({
                'font.size': 12,
                'axes.labelsize': 14,
                'axes.titlesize': 16,
                'xtick.labelsize': 12,
                'ytick.labelsize': 12,
                'legend.fontsize': 12,
                'figure.titlesize': 18
            })
    
    def plot_single_roc(self, fpr: np.ndarray, tpr: np.ndarray, 
                       auc_score: float, label: str = None,
                       save_path: str = None, show: bool = True,
                       highlight_point: Tuple[float, float] = None) -> plt.Figure:
        """
        绘制单个ROC曲线
        
        Args:
            fpr: False Positive Rate
            tpr: True Positive Rate  
            auc_score: AUC分数
            label: 曲线标签
            save_path: 保存路径
            show: 是否显示图像
            highlight_point: 要高亮的点 (specificity, sensitivity)
            
        Returns:
            matplotlib Figure对象
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # 绘制ROC曲线
        if label is None:
            label = f'ROC Curve (AUC = {auc_score:.3f})'
        else:
            label = f'{label} (AUC = {auc_score:.3f})'
        
        ax.plot(fpr * 100, tpr * 100, 'r-', linewidth=2, label=label)
        
        # 绘制对角线（随机分类器）
        ax.plot([0, 100], [0, 100], 'b--', linewidth=1, label='Random Classifier')
        
        # 高亮特定点
        if highlight_point is not None:
            specificity, sensitivity = highlight_point
            fpr_point = (1 - specificity) * 100
            tpr_point = sensitivity * 100
            ax.plot(fpr_point, tpr_point, 'dr', markersize=8, linewidth=3, 
                   label=f'Operating Point (Spec: {specificity:.3f}, Sens: {sensitivity:.3f})')
        
        # 设置图像属性
        ax.set_xlabel('1 - Specificity (%)', fontsize=12)
        ax.set_ylabel('Sensitivity (%)', fontsize=12)
        ax.set_title('ROC Curve', fontsize=14)
        ax.set_xlim([0, 100])
        ax.set_ylim([0, 100])
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # 设置刻度
        ax.set_xticks(np.arange(0, 101, 20))
        ax.set_yticks(np.arange(0, 101, 20))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC曲线已保存到: {save_path}")
        
        if show:
            plt.show()
        
        return fig
    
    def plot_multiple_roc(self, roc_data_list: List[Dict], 
                         save_path: str = None, show: bool = True) -> plt.Figure:
        """
        绘制多个ROC曲线对比
        
        Args:
            roc_data_list: ROC数据列表，每个元素包含fpr, tpr, auc, label
            save_path: 保存路径
            show: 是否显示图像
            
        Returns:
            matplotlib Figure对象
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(roc_data_list)))
        
        for i, data in enumerate(roc_data_list):
            fpr = data['fpr']
            tpr = data['tpr'] 
            auc_score = data['auc']
            label = data.get('label', f'Model {i+1}')
            
            ax.plot(fpr * 100, tpr * 100, 
                   color=colors[i], linewidth=2,
                   label=f'{label} (AUC = {auc_score:.3f})')
        
        # 绘制对角线
        ax.plot([0, 100], [0, 100], 'k--', linewidth=1, alpha=0.5, 
               label='Random Classifier')
        
        ax.set_xlabel('1 - Specificity (%)', fontsize=12)
        ax.set_ylabel('Sensitivity (%)', fontsize=12) 
        ax.set_title('ROC Curves Comparison', fontsize=14)
        ax.set_xlim([0, 100])
        ax.set_ylim([0, 100])
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC对比图已保存到: {save_path}")
        
        if show:
            plt.show()
            
        return fig

class ROCAnalyzer:
    """ROC分析器主类 - 复现MATLAB脚本功能"""
    
    def __init__(self, save_dir: str = './roc_results'):
        """
        初始化ROC分析器
        
        Args:
            save_dir: 结果保存目录
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.metrics_calculator = ROCMetrics()
        self.curve_plotter = ROCCurve()
        
        logger.info(f"ROC分析器初始化完成，结果保存目录: {self.save_dir}")
    
    def process_probability_data(self, data_file: str, output_dir: str = None) -> Dict[str, np.ndarray]:
        """
        处理概率数据文件（类似get_probability_mat.m的功能）
        
        Args:
            data_file: 数据文件路径，格式: [index, true_label, prob_class0, prob_class1]
            output_dir: 输出目录
            
        Returns:
            处理后的数据字典
        """
        if output_dir is None:
            output_dir = self.save_dir
        else:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"处理概率数据文件: {data_file}")
        
        # 加载数据
        try:
            if data_file.endswith('.txt'):
                data = np.loadtxt(data_file)
            elif data_file.endswith('.npy'):
                data = np.load(data_file)
            else:
                raise ValueError(f"不支持的文件格式: {data_file}")
        except Exception as e:
            logger.error(f"加载数据文件失败: {e}")
            raise
        
        # 分离正负样本
        data_positive = []  # 真实标签为0（正常）
        data_negative = []  # 真实标签为1（患病）
        
        for i in range(len(data)):
            if data[i, 1] == 0:  # 正常样本
                # [index, true_label, prob_normal, prob_disease]
                sample_data = [
                    data[i, 0],  # index
                    data[i, 1],  # true label
                    1 - data[i, 3],  # prob_normal = 1 - prob_disease
                    data[i, 3]   # prob_disease
                ]
                data_positive.append(sample_data)
            
            elif data[i, 1] == 1:  # 患病样本
                sample_data = [
                    data[i, 0],  # index
                    data[i, 1],  # true label  
                    1 - data[i, 3],  # prob_normal = 1 - prob_disease
                    data[i, 3]   # prob_disease
                ]
                data_negative.append(sample_data)
        
        data_positive = np.array(data_positive)
        data_negative = np.array(data_negative)
        
        logger.info(f"正常样本数: {len(data_positive)}")
        logger.info(f"患病样本数: {len(data_negative)}")
        
        # 保存分离后的数据
        file_base = Path(data_file).stem
        np.save(output_dir / f"{file_base}_0.npy", data_positive)
        np.save(output_dir / f"{file_base}_1.npy", data_negative) 
        
        # 准备用于ROC分析的数据
        y_true = data[:, 1].astype(int)
        y_prob = data[:, 3]  # 患病概率
        
        return {
            'y_true': y_true,
            'y_prob': y_prob,
            'data_positive': data_positive,
            'data_negative': data_negative,
            'file_base': file_base
        }
    
    def analyze_roc(self, y_true: np.ndarray, y_prob: np.ndarray, 
                   threshold: float = 0.5, step_size: float = 0.001,
                   model_name: str = 'model', save_results: bool = True) -> Dict:
        """
        完整的ROC分析（复现draw_roc.m的功能）
        
        Args:
            y_true: 真实标签
            y_prob: 预测概率
            threshold: 用于计算指标的阈值
            step_size: ROC曲线计算的步长
            model_name: 模型名称
            save_results: 是否保存结果
            
        Returns:
            分析结果字典
        """
        logger.info(f"开始ROC分析: {model_name}")
        logger.info(f"样本总数: {len(y_true)}")
        logger.info(f"正样本数: {np.sum(y_true == 1)}")
        logger.info(f"负样本数: {np.sum(y_true == 0)}")
        
        # 1. 计算ROC曲线数据
        roc_data = self.metrics_calculator.calculate_roc_data(y_true, y_prob, step_size)
        fpr, tpr, thresholds = roc_data['fpr'], roc_data['tpr'], roc_data['thresholds']
        
        # 2. 计算AUC
        auc_sklearn = auc(fpr, tpr)
        auc_manual = self.metrics_calculator.calculate_auc_manual(fpr, tpr)
        
        # 3. 在指定阈值下计算指标
        threshold_metrics = self.metrics_calculator.calculate_metrics_at_threshold(
            y_true, y_prob, threshold
        )
        
        # 4. 计算错分样本数量
        y_pred = (y_prob >= threshold).astype(int)
        
        # 错分的负样本（正常被误诊为患病）
        wrong_negative = np.sum((y_true == 0) & (y_pred == 1))
        # 错分的正样本（患病被误诊为正常） 
        wrong_positive = np.sum((y_true == 1) & (y_pred == 0))
        
        # 5. 整理结果
        results = {
            'model_name': model_name,
            'threshold': threshold,
            'step_size': step_size,
            
            # ROC曲线数据
            'fpr': fpr,
            'tpr': tpr,
            'thresholds': thresholds,
            
            # AUC
            'auc_sklearn': auc_sklearn,
            'auc_manual': auc_manual,
            
            # 阈值处的指标
            'accuracy': threshold_metrics['accuracy'],
            'precision': threshold_metrics['precision'],
            'recall': threshold_metrics['recall'],
            'sensitivity': threshold_metrics['sensitivity'],
            'specificity': threshold_metrics['specificity'],
            'f1_score': threshold_metrics['f1_score'],
            'f2_score': threshold_metrics['f2_score'],
            
            # 混淆矩阵
            'tp': threshold_metrics['tp'],
            'tn': threshold_metrics['tn'],
            'fp': threshold_metrics['fp'],
            'fn': threshold_metrics['fn'],
            
            # 错分统计
            'wrong_negative': int(wrong_negative),
            'wrong_positive': int(wrong_positive),
            
            # 操作点
            'operating_point': {
                'specificity': threshold_metrics['specificity'],
                'sensitivity': threshold_metrics['sensitivity']
            }
        }
        
        # 6. 绘制ROC曲线
        fig = self.curve_plotter.plot_single_roc(
            fpr, tpr, auc_sklearn, 
            label=model_name,
            highlight_point=(results['operating_point']['specificity'], 
                           results['operating_point']['sensitivity']),
            save_path=self.save_dir / f"{model_name}_roc_curve.png" if save_results else None,
            show=False
        )
        
        # 7. 保存结果
        if save_results:
            # 保存详细结果
            results_file = self.save_dir / f"{model_name}_roc_results.json"
            with open(results_file, 'w') as f:
                # 转换numpy数组为list以便JSON序列化
                json_results = {}
                for key, value in results.items():
                    if isinstance(value, np.ndarray):
                        json_results[key] = value.tolist()
                    else:
                        json_results[key] = value
                json.dump(json_results, f, indent=2)
            
            # 保存ROC曲线数据
            roc_curve_data = {
                'fpr': fpr,
                'tpr': tpr,
                'thresholds': thresholds,
                'auc': auc_sklearn
            }
            np.save(self.save_dir / f"{model_name}_roc_data.npy", roc_curve_data)
            
            logger.info(f"结果已保存到: {self.save_dir}")
        
        # 8. 打印结果摘要
        self._print_results_summary(results)
        
        return results
    
    def analyze_multiple_models(self, models_data: List[Dict], 
                              save_comparison: bool = True) -> Dict:
        """
        分析多个模型的ROC性能并绘制对比图
        
        Args:
            models_data: 模型数据列表，每个元素包含name, y_true, y_prob
            save_comparison: 是否保存对比结果
            
        Returns:
            对比结果字典
        """
        logger.info(f"开始多模型ROC对比分析，共{len(models_data)}个模型")
        
        all_results = []
        roc_comparison_data = []
        
        # 分析每个模型
        for model_data in models_data:
            name = model_data['name']
            y_true = model_data['y_true']
            y_prob = model_data['y_prob']
            
            # 单模型分析
            results = self.analyze_roc(
                y_true, y_prob, 
                model_name=name,
                save_results=False  # 先不保存，统一在最后保存
            )
            
            all_results.append(results)
            
            # 准备对比数据
            roc_comparison_data.append({
                'fpr': results['fpr'],
                'tpr': results['tpr'],
                'auc': results['auc_sklearn'],
                'label': name
            })
        
        # 绘制对比图
        comparison_fig = self.curve_plotter.plot_multiple_roc(
            roc_comparison_data,
            save_path=self.save_dir / "models_roc_comparison.png" if save_comparison else None,
            show=False
        )
        
        # 创建对比表格
        comparison_table = self._create_comparison_table(all_results)
        
        comparison_results = {
            'individual_results': all_results,
            'comparison_table': comparison_table,
            'roc_comparison_data': roc_comparison_data
        }
        
        # 保存对比结果
        if save_comparison:
            with open(self.save_dir / "models_comparison.json", 'w') as f:
                # 处理numpy数组
                json_results = {}
                for key, value in comparison_results.items():
                    if key == 'roc_comparison_data':
                        json_value = []
                        for item in value:
                            json_item = {}
                            for k, v in item.items():
                                if isinstance(v, np.ndarray):
                                    json_item[k] = v.tolist()
                                else:
                                    json_item[k] = v
                            json_value.append(json_item)
                        json_results[key] = json_value
                    else:
                        json_results[key] = value
                
                json.dump(json_results, f, indent=2)
            
            logger.info(f"多模型对比结果已保存到: {self.save_dir}")
        
        # 打印对比摘要
        self._print_comparison_summary(comparison_table)
        
        return comparison_results
    
    def _create_comparison_table(self, results_list: List[Dict]) -> Dict:
        """创建模型对比表格"""
        comparison = {
            'model_names': [],
            'auc': [],
            'sensitivity': [],
            'specificity': [],
            'accuracy': [],
            'precision': [],
            'f1_score': []
        }
        
        for results in results_list:
            comparison['model_names'].append(results['model_name'])
            comparison['auc'].append(results['auc_sklearn'])
            comparison['sensitivity'].append(results['sensitivity'])
            comparison['specificity'].append(results['specificity'])
            comparison['accuracy'].append(results['accuracy'])
            comparison['precision'].append(results['precision'])
            comparison['f1_score'].append(results['f1_score'])
        
        return comparison
    
    def _print_results_summary(self, results: Dict):
        """打印结果摘要"""
        print("\n" + "="*60)
        print(f"ROC分析结果: {results['model_name']}")
        print("="*60)
        print(f"AUC: {results['auc_sklearn']:.4f}")
        print(f"准确率: {results['accuracy']:.4f}")
        print(f"敏感性(召回率): {results['sensitivity']:.4f}")
        print(f"特异性: {results['specificity']:.4f}")
        print(f"精确率: {results['precision']:.4f}")
        print(f"F1分数: {results['f1_score']:.4f}")
        print(f"F2分数: {results['f2_score']:.4f}")
        print("\n混淆矩阵:")
        print(f"TN: {results['tn']:4d}  FP: {results['fp']:4d}")
        print(f"FN: {results['fn']:4d}  TP: {results['tp']:4d}")
        print(f"\n错分样本:")
        print(f"误诊正常样本: {results['wrong_negative']}")
        print(f"漏诊患病样本: {results['wrong_positive']}")
        print("="*60)
    
    def _print_comparison_summary(self, comparison: Dict):
        """打印对比摘要"""
        print("\n" + "="*80)
        print("多模型性能对比")
        print("="*80)
        print(f"{'模型名称':<20} {'AUC':<8} {'敏感性':<8} {'特异性':<8} {'准确率':<8} {'F1':<8}")
        print("-"*80)
        
        for i in range(len(comparison['model_names'])):
            print(f"{comparison['model_names'][i]:<20} "
                  f"{comparison['auc'][i]:<8.4f} "
                  f"{comparison['sensitivity'][i]:<8.4f} "
                  f"{comparison['specificity'][i]:<8.4f} "
                  f"{comparison['accuracy'][i]:<8.4f} "
                  f"{comparison['f1_score'][i]:<8.4f}")
        
        print("="*80)
