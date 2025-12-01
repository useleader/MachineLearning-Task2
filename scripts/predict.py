"""
预测脚本
"""
import argparse
import yaml
import torch
import numpy as np
from pathlib import Path
import logging
from PIL import Image
import json

from utils.config import load_config
from utils.logger import setup_logger
from datasets.transforms import MedicalImageTransforms
from models.model_factory import ModelFactory

def load_image(image_path, transform):
    """加载并预处理图像"""
    image = Image.open(image_path).convert('RGB')
    
    if transform:
        image = transform(image)
    
    return image.unsqueeze(0)  # 添加batch维度

def predict_single_image(model, image_tensor, device):
    """预测单张图像"""
    model.eval()
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        prediction = torch.argmax(outputs, dim=1)
    
    return prediction.cpu().item(), probabilities.cpu().numpy()[0]

def predict_with_tta(model, image, tta_transforms, device):
    """使用TTA预测"""
    model.eval()
    all_predictions = []
    all_probabilities = []
    
    with torch.no_grad():
        for transform in tta_transforms:
            # 对原始PIL图像应用变换
            transformed_image = transform(image).unsqueeze(0).to(device)
            
            outputs = model(transformed_image)
            probabilities = torch.softmax(outputs, dim=1)
            
            all_probabilities.append(probabilities.cpu().numpy()[0])
    
    # 平均概率
    avg_probabilities = np.mean(all_probabilities, axis=0)
    prediction = np.argmax(avg_probabilities)
    
    return prediction, avg_probabilities

def main():
    parser = argparse.ArgumentParser(description='医学图像分类模型预测')
    parser.add_argument('--config', type=str, default='config.yaml', help='配置文件路径')
    parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点路径')
    parser.add_argument('--input', type=str, required=True, help='输入图像路径或目录')
    parser.add_argument('--output', type=str, help='输出结果文件路径')
    parser.add_argument('--tta', action='store_true', help='使用测试时增强(TTA)')
    parser.add_argument('--gpu', type=int, help='指定GPU ID')
    parser.add_argument('--batch-size', type=int, default=1, help='批处理大小')
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 设置GPU
    if args.gpu is not None:
        import os
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 设置日志
    logger = setup_logger('predict', level='INFO')
    
    logger.info("=" * 60)
    logger.info("开始模型预测")
    logger.info("=" * 60)
    logger.info(f"模型检查点: {args.checkpoint}")
    logger.info(f"输入: {args.input}")
    logger.info(f"使用设备: {device}")
    
    # 检查输入
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"输入路径不存在: {input_path}")
        return
    
    # 收集图像文件
    image_files = []
    if input_path.is_file():
        image_files.append(input_path)
    elif input_path.is_dir():
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            image_files.extend(input_path.glob(ext))
            image_files.extend(input_path.glob(ext.upper()))
    
    if not image_files:
        logger.error("未找到图像文件")
        return
    
    logger.info(f"找到 {len(image_files)} 个图像文件")
    
    # 加载模型
    logger.info("加载模型...")
    model = ModelFactory.load_model(args.checkpoint, config, device)
    model.eval()
    
    # 准备数据变换
    if args.tta:
        logger.info("准备TTA变换")
        tta_transforms = MedicalImageTransforms.get_tta_transforms(
            image_size=config['data']['image_size'],
            num_augments=config['evaluation'].get('tta_augments', 5)
        )
        single_transform = None
    else:
        tta_transforms = None
        single_transform = MedicalImageTransforms.get_val_transforms(
            image_size=config['data']['image_size']
        )
    
    # 类别名称
    class_names = ['正常', '患病']
    
    # 预测结果
    results = []
    
    # 逐个预测
    logger.info("开始预测...")
    for i, image_file in enumerate(image_files):
        logger.info(f"预测 ({i+1}/{len(image_files)}): {image_file.name}")
        
        try:
            # 加载图像
            image = Image.open(image_file).convert('RGB')
            
            if args.tta:
                # TTA预测
                prediction, probabilities = predict_with_tta(
                    model, image, tta_transforms, device
                )
            else:
                # 标准预测
                image_tensor = single_transform(image).unsqueeze(0)
                prediction, probabilities = predict_single_image(
                    model, image_tensor, device
                )
            
            # 记录结果
            result = {
                'filename': image_file.name,
                'filepath': str(image_file),
                'prediction': int(prediction),
                'class_name': class_names[prediction],
                'probabilities': {
                    '正常': float(probabilities[0]),
                    '患病': float(probabilities[1])
                },
                'confidence': float(np.max(probabilities))
            }
            
            results.append(result)
            
            # 打印结果
            logger.info(f"  预测: {class_names[prediction]}")
            logger.info(f"  置信度: {np.max(probabilities):.4f}")
            logger.info(f"  概率: 正常 {probabilities[0]:.4f}, 患病 {probabilities[1]:.4f}")
            
        except Exception as e:
            logger.error(f"预测失败 {image_file}: {str(e)}")
            continue
    
    # 保存结果
    if args.output:
        output_file = Path(args.output)
    else:
        output_file = Path(f"prediction_results_{len(results)}_images.json")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    logger.info(f"预测结果已保存到: {output_file}")
    
    # 统计信息
    if results:
        predictions = [r['prediction'] for r in results]
        normal_count = predictions.count(0)
        disease_count = predictions.count(1)
        
        logger.info("=" * 50)
        logger.info("预测统计")
        logger.info("=" * 50)
        logger.info(f"总计: {len(results)} 张图像")
        logger.info(f"正常: {normal_count} 张 ({normal_count/len(results)*100:.1f}%)")
        logger.info(f"患病: {disease_count} 张 ({disease_count/len(results)*100:.1f}%)")
        logger.info("=" * 50)
    
    logger.info("预测完成！")

if __name__ == "__main__":
    main()
