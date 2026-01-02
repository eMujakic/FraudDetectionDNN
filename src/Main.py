from src.Config import X_PROCESSED_PATH, Y_PROCESSED_PATH, NUM_EPOCHS, K_FOLDS
from src.CrossValTraining import k_folds_training
from src.Evaluation import evaluate_model
from src.utils import get_parameter_input, clear_processed_data


def main(preprocess, retrain, epochs, k):
    if preprocess:
        clear_processed_data(X_PROCESSED_PATH, Y_PROCESSED_PATH)

    new_model = False
    if retrain or preprocess:
        if not epochs:
            epochs = NUM_EPOCHS
        if not k:
            k = K_FOLDS
        k_folds_training(num_epochs=epochs, k=k)
        new_model = True

    evaluate_model(new_model)


if __name__ == "__main__":
    print(r"""
   ___     __                         __  ___   ____              __  __  _____ 
  / _ |___/ _  _____ ____ _______ ___/ / / _ | /  _/ ___ ____ ___/ / /  |/  / / 
 / __ / _  | |/ / _ `/ _ / __/ -_/ _  / / __ |_/ /  / _ `/ _ / _  / / /|_/ / /__
/_/ |_\_,_/|___/\_,_/_//_\__/\__/\_,_/ /_/ |_/___/  \_,_/_//_\_,_/ /_/  /_/____/
""")

    preprocessInput = False
    retrainInput = False
    epochsInput = None
    kFoldsInput = None

    evalInput = (input("Press ENTER to evaluate model, enter any other character to retrain or re-preprocess data: ")).strip()
    if evalInput:
        while True:
            inputTwo = input("Enter 'T' to retrain model or 'P' to re-preprocess data (also retrains the model): ").strip().upper()
            if inputTwo in {"P", "T"}:
                break
            print("Invalid Input")

        if inputTwo == "T":
            retrainInput = True
        elif inputTwo == "P":
            retrainInput = True
            preprocessInput = True

        epochsInput = get_parameter_input("Epoch")
        kFoldsInput = get_parameter_input("K-Folds")

    main(preprocessInput, retrainInput, epochsInput, kFoldsInput)