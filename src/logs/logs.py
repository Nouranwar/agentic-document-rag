import logging
import os

curr_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(curr_dir)
main_dir = os.path.dirname(src_dir)

log_file = os.path.join(main_dir, "logs", "log.log")

logger = logging.getLogger()  
logger.setLevel(logging.INFO)

if not logger.handlers:  # Prevent adding multiple handlers
    handler = logging.FileHandler(log_file)
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)