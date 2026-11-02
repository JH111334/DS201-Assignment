import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BiLstmModel(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, n_layer: int,
                 n_labels: int, padding_idx: int = 0, dropout: float = 0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=padding_idx)
        self.lstm = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size,
                            batch_first=True, num_layers=n_layer, bidirectional=True,
                            dropout=dropout if n_layer > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, n_labels)

    def forward(self, inputs: torch.Tensor, lengths: torch.Tensor):
        embedded_feats = self.embedding(inputs)
        packed = pack_padded_sequence(embedded_feats, lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        features, _ = self.lstm(packed)
        features, _ = pad_packed_sequence(features, batch_first=True,
                                           total_length=inputs.shape[1])
        return self.classifier(self.dropout(features))
