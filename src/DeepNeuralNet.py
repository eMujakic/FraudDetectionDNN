import torch.nn as nn

# Define DNN Model
class DNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes, dropout_rate):
        super(DNN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)           # 1st Fully-Connected Layer
        self.dropout = nn.Dropout(dropout_rate)                 # Dropout Layer
        self.fc2 = nn.Linear(hidden_size, num_classes)          # 2nd Fully-Connected Layer
        self.relu = nn.ReLU()                                   # Relu Activation Layer

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x