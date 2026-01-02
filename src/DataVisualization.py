import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from src.Config import DATASET
from src.Logger import setup_logger

dataset = pd.read_csv(DATASET)
logger = setup_logger("Visualization", "Visualization")

# ==============Prints Data Types==============
try:
    logger.info(f'----DATA TYPES----\n{dataset.dtypes}\n')
except Exception as e:
    logger.error(f"Error retrieving data types: {e}")

# ==============Prints Missing Values==============
try:
    missing_values = dataset.isnull().sum()
    logger.info(f'----MISSING VALUES----\n{missing_values}\n')
except Exception as e:
    logger.error(f"Error calculating missing values: {e}")

# ==============Correlation Matrix==============
try:
    correlation_matrix = dataset.select_dtypes(exclude="object").corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, annot_kws={'size': 8}, cmap='coolwarm', fmt='.2f', square=True)
    plt.title('Correlation Heatmap')
    plt.subplots_adjust(bottom=0.2, left=0.2)
    plt.show()
except Exception as e:
    logger.error(f"Error creating correlation matrix: {e}")


# ==============Bar Chart for Transaction Type==============
try:
    if "type" in dataset.columns:
        type_counts = dataset["type"].value_counts()
        plt.bar(type_counts.index, type_counts.values, color='blue', alpha=0.7, edgecolor='black')
        plt.title("Frequency of Transaction Types")
        plt.xlabel('Types')
        plt.ylabel('Frequency')
        plt.yscale('log')
        plt.show()
    else:
        logger.error("Column 'type' not found in dataset.")
except Exception as e:
    logger.error(f"Error creating bar chart for transaction types: {e}")


# ==============Bar Chart of Transaction Type vs Fraud Frequency==============
try:
    if 'isFraud' in dataset.columns and 'type' in dataset.columns:
        fraud_data = dataset[dataset['isFraud'] == 1]
        agg_data = fraud_data['type'].value_counts()
        agg_data.plot(kind='bar', color='red')
        plt.title('Fraudulent Transactions by Type')
        plt.xlabel('Transaction Type')
        plt.ylabel('Number of Transactions')
        plt.show()
    else:
        logger.error("Required columns 'isFraud' or 'type' not found in dataset.")
except Exception as e:
    logger.error(f"Error creating bar chart for fraudulent transactions: {e}")