import logging
from datetime import datetime
from pathlib import Path



def get_logger(name: str, log_dir: str = "./results/logs") -> logging.Logger:
    """Get a logger with the specified name."""
    
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    # create console handler and set level to debug
    if logger.handlers:
        return logger

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    # create formatter
    fmt = logging.Formatter(fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S")

    saveTime = datetime.now().strftime("%Y%m%d_%H%M%S")
    # create file handler and set level to debug
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)


    fh = logging.FileHandler(log_dir / f"{name}_{saveTime}.log")
    fh.setLevel(logging.DEBUG)

    ch.setFormatter(fmt)
    fh.setFormatter(fmt)
    logger.addHandler(ch)
    logger.addHandler(fh)

    return logger


if __name__ == "__main__":
    # log = get_logger("test")
    log1 = get_logger("test")
    log2 = get_logger("test")
    log1.info("hello")
    # log.info("Hello!")
    # log.warning("something went wrong")
    # log.error("broken")