### Requirements
#### Hardware Requirements
- **Processor**: Multi-core CPU recommended for faster processing. A CUDA capable GPU would be even faster.
- **Memory**: At least 8 GB of RAM.
- **Storage**: Sufficient disk space for data storage and model outputs (at least 2 GB free space).
#### Software Requirements
- **Operating System**: Compatible with Windows, macOS, or Linux.
- **Python**: Version 3.6 or higher.
- **Python Packages**: All packages specified in `requirements.txt`.


### Instructions
1. **Run the Script**: Execute the script `src/main.py` to start the model training and evaluation process.
2. **User Inputs**:
   - You will be prompted to either evaluate the optimal model or retrain it:
     - Press ENTER to evaluate the model.
     - If you want to retrain the model or re-process the data:
       - Enter any character to proceed with retraining or preprocessing.
       - If you choose to retrain, specify whether to preprocess data or not:
       - Enter T to retrain the model.
       - Enter P to preprocess data (this will also retrain the model).
       - Input the desired number of epochs and k-folds when prompted (At least 2).

### Configuration
Constants: Configuration parameters such as paths and default values are defined in `src/Config.py`:
- **DATASET**: Path to the dataset
- **FEATURES_TO_SELECT**: Number of features to keep for RFE
- **PCA_COMPONENTS**: Number of components to keep for Principal Component Analysis (PCA).
- **X_PROCESSED_PATH**: Path to save the processed feature data.
- **Y_PROCESSED_PATH**: Path to save the processed target data.
- **HIDDEN_STATE**: Number of neurons in the hidden layer.
- **DROPOUT_RATE**: Dropout rate for regularization.
- **NUM_EPOCHS**: Number of training epochs.
- **OUTPUT_SIZE**: Output size for the model (1 for binary classification).
- **BATCH_SIZE**: Size of batches for training.
- **LEARNING_RATE**: Learning rate for the optimizer.
- **K_FOLDS**: Number of folds for cross-validation.
- **POS_WEIGHT**: Class weighting to account for uneven label distribution.
- **OUTPUT_THRESHOLD**: Threshold for positive predictions.

### Project Structure
- `logs/`: Relevant logs can be found here.
- `figures/`: Relevant figures can be found here, such as confusion matrices or bar charts.
- `models`: The saved models can be found here.
- `data`: The datasets can be found here.
- `src`: All source code is found here.
