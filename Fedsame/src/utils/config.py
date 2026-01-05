"""
配置文件加载和管理
"""

import yaml
import os
from typing import Dict, Any


class Config:
    """配置类"""

    def __init__(self, config_dict: Dict[str, Any]):
        """
        Args:
            config_dict: 配置字典
        """
        self._config = config_dict

    def __getattr__(self, key):
        value = self._config.get(key)
        if isinstance(value, dict):
            return Config(value)
        return value

    def __getitem__(self, key):
        return self.__getattr__(key)

    def get(self, key, default=None):
        """获取配置项"""
        return self._config.get(key, default)

    def to_dict(self) -> Dict:
        """转换为字典"""
        return self._config

    def __repr__(self):
        return f"Config({self._config})"


def load_config(config_path: str) -> Config:
    """
    加载YAML配置文件

    Args:
        config_path: 配置文件路径

    Returns:
        config: 配置对象
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)

    return Config(config_dict)


def save_config(config: Config, save_path: str):
    """
    保存配置到YAML文件

    Args:
        config: 配置对象
        save_path: 保存路径
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with open(save_path, 'w', encoding='utf-8') as f:
        yaml.dump(config.to_dict(), f, default_flow_style=False)

    print(f"✓ Config saved to {save_path}")


if __name__ == "__main__":
    # 测试配置加载
    print("=== Testing Config ===")

    config_path = "../../configs/synthetic.yaml"
    if os.path.exists(config_path):
        config = load_config(config_path)

        print(f"Data type: {config.data.type}")
        print(f"Num tasks: {config.data.num_tasks}")
        print(f"Learning rate: {config.training.learning_rate}")
        print(f"Alpha prior: {config.fedsame.alpha_prior}")

        print("\n✓ Config loaded successfully!")
    else:
        print(f"Config file not found: {config_path}")
