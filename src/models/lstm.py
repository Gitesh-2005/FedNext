"""Recurrent language model for next-token classification."""
import torch
from torch import nn


class LSTMLanguageModel(nn.Module):
    """Embedding, multi-layer LSTM and vocabulary projection."""

    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers=1,
                 dropout=0.0, rnn_type="LSTM", bidirectional=False):
        super().__init__()
        if rnn_type.upper() != "LSTM":
            raise ValueError(f"Unsupported recurrent model: {rnn_type}")
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * self.num_directions, vocab_size)

    def forward(self, x, hidden=None):
        embedded = self.embedding(x)
        _, (h, c) = self.lstm(embedded, hidden)
        if self.bidirectional:
            final = torch.cat((h[-2], h[-1]), dim=-1)
        else:
            final = h[-1]
        return self.fc(self.dropout(final)), (h, c)

    def init_hidden(self, batch_size, device):
        shape = (self.num_layers * self.num_directions, batch_size, self.hidden_dim)
        parameter = next(self.parameters())
        return (parameter.new_zeros(shape, device=device),
                parameter.new_zeros(shape, device=device))

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def predict_next(self, context, top_k=5):
        if context.ndim == 1:
            context = context.unsqueeze(0)
        if context.ndim != 2 or context.size(0) != 1 or context.size(1) == 0:
            raise ValueError("Expected a nonempty single token sequence")
        if not 1 <= top_k <= self.vocab_size:
            raise ValueError("top_k must be between 1 and the vocabulary size")
        was_training = self.training
        try:
            self.eval()
            logits, _ = self(context)
            probabilities = torch.softmax(logits[0], dim=-1)
            values, indices = torch.topk(probabilities, top_k)
            return indices, values
        finally:
            self.train(was_training)
