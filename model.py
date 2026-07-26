import torch.nn as nn

class LSTMModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=9,
            hidden_size=64,
            num_layers=3,
            dropout=0.3,
            batch_first=True
        )

        self.dropout = nn.Dropout(0.5)

        self.fc = nn.Linear(64, 6)

    def forward(self, x):

        _, (h_n, _) = self.lstm(x)

        x = self.dropout(h_n[-1])

        return self.fc(x)