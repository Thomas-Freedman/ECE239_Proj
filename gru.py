import torch
import torch.nn as nn


class TimeSeriesGRU(nn.Module):
    def __init__(
        self,
        input_length,
        input_channels=1,
        num_classes=31,
        hidden_size=128,
        num_layers=3,
        dropout=0.3,
    ):
        super().__init__()
        self.input_length = input_length
        self.num_classes = num_classes

        self.gru = nn.GRU(
            input_size=input_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def _prepare_input(self, x):
        if x.ndim == 2:
            x = x.unsqueeze(-1)
        elif x.ndim == 3:
            if x.size(-1) == self.gru.input_size:
                pass
            elif x.size(1) == self.gru.input_size:
                x = x.transpose(1, 2)
            else:
                raise ValueError(
                    "Expected input with shape [batch, seq_len], [batch, seq_len, channels], "
                    "or [batch, channels, seq_len] matching the configured input_channels."
                )
        else:
            raise ValueError(
                "Expected input with shape [batch, seq_len], [batch, seq_len, channels], "
                "or [batch, channels, seq_len]."
            )

        return x.float()

    def forward(self, x):
        x = self._prepare_input(x)
        _, h_n = self.gru(x)  # h_n shape: (num_layers, batch_size, hidden_size)
        h_n = h_n[-1]  # Take the last layer's hidden state
        return self.classifier(h_n)

    def embeddings(self, x):
        x = self._prepare_input(x)
        _, h_n = self.gru(x)
        return h_n[-1]

    def predict_prob(self, x):
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)

    def predict(self, x):
        probabilities = self.predict_prob(x)
        return torch.argmax(probabilities, dim=1)
    
class convGRU(nn.Module):
    def __init__(
        self,
        input_length,
        input_channels=1,
        num_classes=31,
        hidden_size=128,
        num_gru=2,
        dropout=0.3,
    ):
        super().__init__()
        self.input_length = input_length
        self.input_channels = input_channels
        self.num_classes = num_classes

        self.conv = nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
        )

        self.gru = nn.GRU(
            input_size=64,
            hidden_size=hidden_size,
            num_layers= num_gru,
            batch_first=True,
            dropout=dropout if num_gru > 1 else 0.0,
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )
    
    def _prepare_input(self, x):
        if x.ndim == 2:
            if self.input_channels != 1:
                raise ValueError(
                    "2D input is only supported when input_channels=1. "
                    "Provide a 3D tensor for multi-channel inputs."
                )
            x = x.unsqueeze(1)
        elif x.ndim == 3:
            if x.size(1) == self.input_channels:
                pass
            elif x.size(-1) == self.input_channels:
                x = x.transpose(1, 2)
            else:
                raise ValueError(
                    "Expected input with shape [batch, seq_len], [batch, seq_len, channels], "
                    "or [batch, channels, seq_len] matching the configured input_channels."
                )
        else:
            raise ValueError(
                "Expected input with shape [batch, seq_len], [batch, seq_len, channels], "
                "or [batch, channels, seq_len]."
            )

        return x.float()

    def forward(self, x):
        x = self._prepare_input(x)
        x = self.conv(x)
        x = x.transpose(1, 2)  # (batch, seq_len, conv_channels)
        _, h_n = self.gru(x)  # h_n shape: (num_layers, batch_size, hidden_size)
        h_n = h_n[-1]  # Take the last layer's hidden state
        return self.classifier(h_n)

    def embeddings(self, x):
        x = self._prepare_input(x)
        x = self.conv(x)
        x = x.transpose(1, 2)
        _, h_n = self.gru(x)
        return h_n[-1]

    def predict_prob(self, x):
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)

    def predict(self, x):
        probabilities = self.predict_prob(x)
        return torch.argmax(probabilities, dim=1)