from src.Logger import setup_logger
import os

logger = setup_logger("Config", "Config")

# ==============PREPROCESSING==============
DATASET = "../data/onlinefraud.csv"     # Path to dataset
FEATURES_TO_SELECT = 9                  # Number of features to keep for RFE
PCA_COMPONENTS = 6                      # Number of features to keep for PCA
INPUT_SIZE = PCA_COMPONENTS
X_PROCESSED_PATH = "../data/X_processed.npy"
Y_PROCESSED_PATH = "../data/y_processed.npy"

# ==============MODEL==============
HIDDEN_STATE = 64                       # Number of hidden layer neurons
DROPOUT_RATE = 0.15

# ==============TRAINING==============
NUM_EPOCHS = 10
OUTPUT_SIZE = 1                         # 1 for binary classification
BATCH_SIZE = 32
LEARNING_RATE = 0.001
K_FOLDS = 5
POS_WEIGHT = 2                          # Class weighting to account for uneven label distribution

# ==============EVALUATION==============
OUTPUT_THRESHOLD = 0.6                  # Threshold for positive prediction

# ==============TESTS==============
# Check if the dataset path exists
if not os.path.exists(DATASET):
    logger.error(f"Dataset not found at path: {DATASET}.")
    raise FileNotFoundError(f"Dataset not found at path: {DATASET}.")

# Check that PCA_COMPONENTS is less than FEATURES_TO_SELECT
if not (PCA_COMPONENTS <= FEATURES_TO_SELECT):
    logger.error(f"PCA_COMPONENTS {PCA_COMPONENTS} is not <= FEATURES_TO_SELECT {FEATURES_TO_SELECT}.")
    raise ValueError(f"PCA_COMPONENTS {PCA_COMPONENTS} is not <= FEATURES_TO_SELECT {FEATURES_TO_SELECT}.")

# Check if DROPOUT_RATE is valid
if not (DROPOUT_RATE < 1):
    logger.error(f"DROPOUT_RATE {DROPOUT_RATE} must be less than 1.")
    raise ValueError("Invalid DROPOUT_RATE.")

# Check if OUTPUT_THRESHOLD is valid
if not (0 <= OUTPUT_THRESHOLD <= 1):
    logger.error(f"OUTPUT_THRESHOLD {OUTPUT_THRESHOLD} is not between 0 and 1.")
    raise ValueError("Invalid OUTPUT_THRESHOLD.")

# Check if NUM_EPOCHS is valid
if not (0 < NUM_EPOCHS):
    logger.error(f"NUM_EPOCHS {NUM_EPOCHS} must be greater than 1.")
    raise ValueError("Invalid NUM_EPOCHS.")

# Check if K_FOLDS is valid
if not (K_FOLDS >= 2):
    logger.error(f"K_FOLDS {K_FOLDS} must be 1 or more.")
    raise ValueError("Invalid K_FOLDS.")