import torch
import torch.nn as nn


class TimeSeriesCNN(nn.Module):
    def __init__(
        self,
        input_length=None,
        num_classes=66,
        input_channels=1,
        dropout=0.1,
    ):
        super().__init__()
        self.input_length = input_length
        self.num_classes = num_classes

        self.features = nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def _prepare_input(self, x):
        if x.ndim == 2:
            x = x.unsqueeze(1)
        elif x.ndim != 3:
            raise ValueError(
                "Expected input with shape [batch, seq_len] or [batch, channels, seq_len]"
            )

        return x.float()

    def forward(self, x):
        x = self._prepare_input(x)
        x = self.features(x)
        return self.classifier(x)
    
    def embeddings(self, x):
        x = self.features(x)
        return torch.flatten(x, start_dim=1)

    def predict_prob(self, x):
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)

    def predict(self, x):
        probabilities = self.predict_prob(x)
        return torch.argmax(probabilities, dim=1)
    

#-------------- 
    
class FlowImageCNN(nn.Module):
    def __init__(
        self,
        input_channels=1,
        num_classes=66,
        dropout=0.3,
    ):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)
    
    def embeddings(self, x):
        x = self.features(x)
        return torch.flatten(x, start_dim=1)

    def predict_prob(self, x):
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)

    def predict(self, x):
        probabilities = self.predict_prob(x)
        return torch.argmax(probabilities, dim=1)