"""LSTM crop classifier — architecture per thesis report §4.2.1:
single LSTM layer (64 units) -> Dense(128, dropout 0.2) -> Dense(64, dropout 0.4) -> softmax.
"""
import torch
from torch import nn


class CropLSTM(nn.Module):
    def __init__(self, input_size: int, num_classes: int, lstm_units: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=lstm_units, batch_first=True)
        self.dense1 = nn.Linear(lstm_units, 128)
        self.drop1 = nn.Dropout(0.2)
        self.dense2 = nn.Linear(128, 64)
        self.drop2 = nn.Dropout(0.4)
        self.out = nn.Linear(64, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        seq, _ = self.lstm(x)
        h = seq[:, -1, :]
        h = self.drop1(self.relu(self.dense1(h)))
        h = self.drop2(self.relu(self.dense2(h)))
        return self.out(h)


def get_ndarrays(model: nn.Module):
    return [v.detach().cpu().numpy() for v in model.state_dict().values()]


def set_ndarrays(model: nn.Module, ndarrays) -> None:
    keys = list(model.state_dict().keys())
    state_dict = {k: torch.tensor(v) for k, v in zip(keys, ndarrays)}
    model.load_state_dict(state_dict, strict=True)
