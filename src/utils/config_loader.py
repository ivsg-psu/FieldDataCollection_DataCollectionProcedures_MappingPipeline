import yaml
import copy
from src.utils.logger import get_logger

logger = get_logger(__name__)

def load_config(default_path: str, scene_path: str = None) -> dict:
    
    logger.info("Loading config from %s", default_path)

    with open(default_path, 'r') as file:
        default_config = yaml.safe_load(file)
    logger.info("Default config loaded successfully")
    if scene_path is None:
        return default_config
    logger.info("Loading config from %s", scene_path)
    with open(scene_path, 'r') as file:
        scene_config = yaml.safe_load(file)
    logger.info("Scene config loaded successfully")

    return deep_merge(default_config, scene_config)



def deep_merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and key in result and isinstance(result[key], dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


if __name__ == "__main__":
    default_path = 'config/default.yaml'
    
    config = load_config(default_path)
    
