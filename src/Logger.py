import logging
import sys

def setup_logger(name, log_file):
    logger = logging.getLogger(name)

    if not logger.hasHandlers():
        # Create a file handler
        file_handler = logging.FileHandler(f'../logs/{log_file}')
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)

        # Create a console handler
        console_handler = logging.StreamHandler(sys.stdout)

        # Add handlers to the logger
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        logger.setLevel(logging.INFO)

    return logger