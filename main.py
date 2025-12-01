"""
主程序入口
"""
import argparse
import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from scripts.prepare_data import prepare_data
from scripts.train import main as train_main
from scripts.evaluate import main as evaluate_main
from scripts.predict import main as predict_main
from utils.config import load_config
from utils.logger import setup_logger

def main():
    parser = argparse.ArgumentParser(description='医学图像分类项目主程序')
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    # 数据准备子命令
    prepare_parser = subparsers.add_parser('prepare', help='准备数据')
    prepare_parser.add_argument('--config', type=str, default='config.yaml', help='配置文件')
    
    # 训练子命令
    train_parser = subparsers.add_parser('train', help='训练模型')
    train_parser.add_argument('--config', type=str, default='config.yaml', help='配置文件')
    train_parser.add_argument('--experiment', type=str, help='实验名称')
    train_parser.add_argument('--resume', type=str, help='恢复训练检查点')
    train_parser.add_argument('--gpu', type=int, help='GPU ID')
    
    # 评估子命令
    eval_parser = subparsers.add_parser('evaluate', help='评估模型')
    eval_parser.add_argument('--config', type=str, default='config.yaml', help='配置文件')
    eval_parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点')
    eval_parser.add_argument('--data-dir', type=str, help='测试数据目录')
    eval_parser.add_argument('--output-dir', type=str, help='结果输出目录')
    eval_parser.add_argument('--tta', action='store_true', help='使用TTA')
    eval_parser.add_argument('--gpu', type=int, help='GPU ID')
    
    # 预测子命令
    predict_parser = subparsers.add_parser('predict', help='预测图像')
    predict_parser.add_argument('--config', type=str, default='config.yaml', help='配置文件')
    predict_parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点')
    predict_parser.add_argument('--input', type=str, required=True, help='输入图像或目录')
    predict_parser.add_argument('--output', type=str, help='输出文件')
    predict_parser.add_argument('--tta', action='store_true', help='使用TTA')
    predict_parser.add_argument('--gpu', type=int, help='GPU ID')
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    # 设置基本日志
    logger = setup_logger('main', level='INFO')
    
    try:
        if args.command == 'prepare':
            logger.info("执行数据准备...")
            config = load_config(args.config)
            prepare_data(config)
            
        elif args.command == 'train':
            logger.info("执行模型训练...")
            # 修改sys.argv以便train_main可以正确解析参数
            sys.argv = ['train.py'] + sys.argv[2:]  # 移除main.py和train命令
            train_main()
            
        elif args.command == 'evaluate':
            logger.info("执行模型评估...")
            sys.argv = ['evaluate.py'] + sys.argv[2:]
            evaluate_main()
            
        elif args.command == 'predict':
            logger.info("执行模型预测...")
            sys.argv = ['predict.py'] + sys.argv[2:]
            predict_main()
            
    except Exception as e:
        logger.error(f"执行命令时出错: {str(e)}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
