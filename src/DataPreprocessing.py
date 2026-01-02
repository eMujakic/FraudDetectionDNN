import pandas as pd
import torch
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from Config import DATASET, FEATURES_TO_SELECT, PCA_COMPONENTS, BATCH_SIZE, X_PROCESSED_PATH, Y_PROCESSED_PATH
from imblearn.over_sampling import SMOTE
from src.Logger import setup_logger

def data_preprocess():
    logger = setup_logger("Preprocessing", "Preprocessing")
    dataset = pd.read_csv(DATASET)

    # Check if processed data already exists
    try:
        X = np.load(X_PROCESSED_PATH)
        y = np.load(Y_PROCESSED_PATH)
        logger.info("Successfully loaded processed data.")
    except FileNotFoundError:
        logger.warning("Couldn't find processed data...Proceeding with preprocessing.")

        # ==============Transformation==============
        # Drop Name Columns
        dataset = dataset.drop(columns=["nameOrig", "nameDest", "isFlaggedFraud"])

        # Split Independent and Dependent Variables
        X = dataset.iloc[:, :-1].values
        y = dataset.iloc[:, -1].values

        # One-Hot Encode Transaction Type
        ct = ColumnTransformer(transformers=[('encoder', OneHotEncoder(), [1])],remainder='passthrough', verbose_feature_names_out=False)
        X = ct.fit_transform(X)

        # Feature Scaling
        scaler = RobustScaler()
        X = scaler.fit_transform(X)
        logger.info(f"Finished Data Transformation")

        # ==============Feature Selection==============
        # RFE Feature Selection
        model = RandomForestClassifier(n_estimators=10, n_jobs=-2)
        rfe = RFE(model, n_features_to_select=FEATURES_TO_SELECT)
        rfe.fit(X, y.ravel())

        selected_features = pd.DataFrame(X).columns[rfe.support_]
        logger.info(f"Selected Features: {selected_features}")

        X = rfe.transform(X)
        logger.info(f"Finished Feature Selection")

        # ==============Dimensionality Reduction==============
        pca = PCA(n_components=PCA_COMPONENTS)
        X = pca.fit_transform(X)
        logger.info(f"Finished Dimensionality Reduction")

        # ==============Imbalance Handling==============
        smote = SMOTE()
        X, y = smote.fit_resample(X, y)
        logger.info(f"Finished Imbalance Handling")

        # ==============Saving==============
        try:
            np.save(X_PROCESSED_PATH, X)
            np.save(Y_PROCESSED_PATH, y)
            logger.info("Processed data saved successfully.")
        except Exception as e:
            logger.error("Error saving processed data.")


    # =============Splitting=============
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    y_train = y_train.reshape(-1, 1)
    y_test = y_test.reshape(-1, 1)

    # =============Reshaping=============
    training_data = TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train).float())
    train_loader = DataLoader(training_data, batch_size=BATCH_SIZE, shuffle=True)

    test_data = TensorDataset(torch.from_numpy(X_test).float(), torch.from_numpy(y_test).float())
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=True)

    fullDataset = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).float())

    return train_loader, test_loader, fullDataset

if __name__ == "__main__":
    train_loader, test_loader, fullDataset = data_preprocess()