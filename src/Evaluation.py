import torch
from sklearn.metrics import precision_score, f1_score, confusion_matrix, accuracy_score
from DeepNeuralNet import DNN
from Config import INPUT_SIZE, HIDDEN_STATE, OUTPUT_THRESHOLD, OUTPUT_SIZE, DROPOUT_RATE
from Logger import setup_logger
import matplotlib.pyplot as plt
import seaborn as sns
from src.DataPreprocessing import data_preprocess


def evaluate_model(new_model = False):
    logger = setup_logger("ModelEvaluator", "Evaluator")

    model = DNN(INPUT_SIZE, HIDDEN_STATE, OUTPUT_SIZE, DROPOUT_RATE)
    logger.info("==============New Evaluation==============")

    model_path = '../models/optimal_model.pth'

    if new_model:
        model_path = '../models/k_fold_model.pth'

    # Load the pretrained model's state dictionary
    try:
        model.load_state_dict(torch.load(model_path))
        logger.info(f"Loaded model weights from '{model_path}'")
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise

    model.eval()
    preds = []
    all_labels = []

    test_loader = data_preprocess()[1]

    # Predict on Test Set
    try:
        with torch.no_grad():
            for inputs, labels in test_loader:
                outputs = model(inputs)
                predictions = torch.sigmoid(outputs)
                predicted_labels = (predictions > OUTPUT_THRESHOLD).float()

                preds.extend(predicted_labels.cpu().numpy().tolist())  # Move to CPU if using GPU
                all_labels.extend(labels.cpu().numpy().tolist())  # Move to CPU if using GPU
    except Exception as e:
        logger.error(f"Error during predictions: {e}")

    # Calculate Precision
    precision = precision_score(all_labels, preds)
    logger.info(f'Precision: {precision:.4f}')

    # Calculate F1 Score
    f1 = f1_score(all_labels, preds)
    logger.info(f'F1 Score: {f1:.4f}')

    # Calculate Accuracy
    accuracy = accuracy_score(all_labels, preds)
    logger.info(f'Accuracy: {accuracy:.4f}')

    # Calculate and log Confusion Matrix
    cm = confusion_matrix(all_labels, preds)
    logger.info(f'Confusion Matrix:\n{cm}')

    # Visualization of the Confusion Matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=[0, 1], yticklabels=[0, 1])
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title('Confusion Matrix')
    plt.show()

if __name__ == "__main__":
    evaluate_model()