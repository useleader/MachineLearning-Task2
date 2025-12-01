"""
配置管理工具
"""
import yaml
from pathlib import Path
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)

class Config:
    """配置类，支持字典式访问"""
    
    def __init__(self, config_dict: Dict[str, Any]):
        self._config = config_dict
        
    def __getitem__(self, key):
        return self._config[key]
    
    def __setitem__(self, key, value):
        self._config[key] = value
        
    def get(self, key, default=None):
        return self._config.get(key, default)
    
    def update(self, other_dict):
        self._config.update(other_dict)
        
    def to_dict(self):
        return self._config.copy()

def load_config(config_path: str) -> Config:
    """
    加载配置文件
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        Config: 配置对象
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
        
    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)
        
    logger.info(f"成功加载配置文件: {config_path}")
    
    return Config(config_dict)

def save_config(config: Config, save_path: str):
    """
    保存配置文件
    
    Args:
        config: 配置对象
        save_path: 保存路径
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(save_path, 'w', encoding='utf-8') as f:
        yaml.dump(config.to_dict(), f, default_flow_style=False, 
                 allow_unicode=True, indent=2)
        
    logger.info(f"配置文件已保存到: {save_path}")
