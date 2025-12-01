"""
模型导出脚本
"""
import argparse
import torch
import logging
from pathlib import Path

from utils.config import load_config
from utils.logger import setup_logger
from models.model_factory import ModelFactory

def export_to_onnx(model, example_input, output_path):
    """导出为ONNX格式"""
    logger = logging.getLogger(__name__)
    
    model.eval()
    
    # 导出ONNX
    torch.onnx.export(
        model,
        example_input,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    logger.info(f"模型已导出为ONNX格式: {output_path}")

def export_to_torchscript(model, example_input, output_path):
    """导出为TorchScript格式"""
    logger = logging.getLogger(__name__)
    
    model.eval()
    
    # 使用tracing导出
    traced_model = torch.jit.trace(model, example_input)
    traced_model.save(output_path)
    
    logger.info(f"模型已导出为TorchScript格式: {output_path}")

def export_state_dict(model, output_path):
    """导出模型状态字典"""
    logger = logging.getLogger(__name__)
    
    state_dict = model.state_dict()
    torch.save(state_dict, output_path)
    
    logger.info(f"模型状态字典已保存: {output_path}")

def main():
    parser = argparse.ArgumentParser(description='模型导出工具')
    parser.add_argument('--config', type=str, default='config.yaml', help='配置文件路径')
    parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点路径')
    parser.add_argument('--output-dir', type=str, required=True, help='输出目录')
    parser.add_argument('--formats', type=str, nargs='+', 
                       choices=['onnx', 'torchscript', 'state_dict'], 
                       default=['onnx'], help='导出格式')
    parser.add_argument('--name', type=str, help='导出文件名前缀')
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 设置日志
    logger = setup_logger('export', level='INFO')
    
    logger.info("=" * 60)
    logger.info("开始模型导出")
    logger.info("=" * 60)
    logger.info(f"模型检查点: {args.checkpoint}")
    logger.info(f"导出格式: {args.formats}")
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    
    # 加载模型
    logger.info("加载模型...")
    model = ModelFactory.load_model(args.checkpoint, config, device)
    model.eval()
    
    # 创建示例输入
    image_size = config['data']['image_size']
    example_input = torch.randn(1, 3, image_size, image_size).to(device)
    
    # 验证模型可以正常前向传播
    logger.info("验证模型...")
    with torch.no_grad():
        output = model(example_input)
        logger.info(f"模型输出形状: {output.shape}")
    
    # 生成文件名
    if args.name:
        base_name = args.name
    else:
        checkpoint_path = Path(args.checkpoint)
        base_name = checkpoint_path.stem  # 不带扩展名的文件名
    
    # 导出模型
    for format_name in args.formats:
        logger.info(f"导出 {format_name.upper()} 格式...")
        
        try:
            if format_name == 'onnx':
                output_path = output_dir / f"{base_name}.onnx"
                export_to_onnx(model, example_input, output_path)
                
            elif format_name == 'torchscript':
                output_path = output_dir / f"{base_name}.pt"
                export_to_torchscript(model, example_input, output_path)
                
            elif format_name == 'state_dict':
                output_path = output_dir / f"{base_name}_state_dict.pth"
                export_state_dict(model, output_path)
            
        except Exception as e:
            logger.error(f"导出 {format_name} 格式失败: {str(e)}")
            continue
    
    # 保存配置文件
    config_path = output_dir / f"{base_name}_config.yaml"
    import yaml
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    logger.info(f"配置文件已保存: {config_path}")
    
    logger.info("=" * 60)
    logger.info("模型导出完成！")
    logger.info(f"输出目录: {output_dir}")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()
