import torch
import torch.optim as optim
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset
from DeepNeuralNet import DNN
from Config import INPUT_SIZE, HIDDEN_STATE, LEARNING_RATE, OUTPUT_SIZE, BATCH_SIZE, POS_WEIGHT, \
    DROPOUT_RATE, NUM_EPOCHS, K_FOLDS
from src.DataPreprocessing import data_preprocess
from src.Logger import setup_logger
from src.Training import train_model, validation_loop


def k_folds_training(num_epochs=NUM_EPOCHS, k=K_FOLDS):
    logger = setup_logger("CrossValTraining", "CrossValTraining")

    kf = StratifiedKFold(n_splits=k, shuffle=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # Uses cuda device if available
    fullDataset = data_preprocess()[2]
    features, labels = fullDataset.tensors

    logger.info("==============New CrossValTraining==============")
    logger.info(f"hyperparameters = NUM_EPOCHS:{num_epochs} HIDDEN_STATE:{HIDDEN_STATE} "
                f"POS_WEIGHT:{POS_WEIGHT} DROPOUT RATE:{DROPOUT_RATE} K-FOLDS:{k}")

    best_val_loss = float('inf')
    for fold, (train_idx, val_idx) in enumerate(kf.split(features.numpy(), labels.numpy())):
        logger.info(f'--Fold {fold + 1}/{k}--')

        # Create data loaders for the current k fold
        train_subset = Subset(fullDataset, train_idx)
        val_subset = Subset(fullDataset, val_idx)

        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False)

        # Initialize Model, Optimizer, and Loss Function
        model = DNN(INPUT_SIZE, HIDDEN_STATE, OUTPUT_SIZE, DROPOUT_RATE).to(device)
        weight = torch.tensor([POS_WEIGHT]).to(device)  # Formats positive class weight
        criterion = nn.BCEWithLogitsLoss(pos_weight=weight)  # Loss function for binary classification
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)  # Adam optimizer

        # Train the model with validation
        train_model(train_loader, model, criterion, optimizer, num_epochs, device, logger)

        # Validation Loop after training
        avg_val_loss = validation_loop(model, val_loader, criterion)

        logger.info(f'Validation Loss for fold {fold + 1}: {avg_val_loss:.4f}')

        # Save the best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            try:
                with torch.no_grad():
                    torch.save(model.state_dict(), '../models/k_fold_model.pth')
                logger.info("Model saved to '../models/k_fold_model.pth'")
            except Exception as e:
                logger.error("Error saving the model: %s", e)

if __name__ == "__main__":
    k_folds_training()