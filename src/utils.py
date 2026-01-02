import os

def get_parameter_input(parameter):
    while True:
        user_input = input(f"Enter Number of {parameter} (or press Enter to use default): ")
        if user_input.strip() == "":  # If the user presses Enter, return the default
            return None
        try:
            inputVal = int(user_input)
            if inputVal > 0 or (parameter == "K-Folds" and inputVal < 2):
                return inputVal
            else:
                print("Please enter a positive integer.")
        except ValueError:
            print("Invalid input. Please enter a valid integer or press Enter to use the default.")

def clear_processed_data(xPath, yPath):
    if os.path.exists(xPath):
        os.remove(xPath)
    if os.path.exists(yPath):
        os.remove(yPath)