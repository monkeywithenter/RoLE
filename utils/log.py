import sys
from loguru import logger

def setup_logger():
    """
    Configures Loguru with a clean format: YYYY-MM-DD HH:mm:ss | LEVEL | Message
    """
    logger.remove()
    logger.add(
        sys.stderr, 
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
               "<level>{level}</level> | "
               "<level>{message}</level>"
    )
