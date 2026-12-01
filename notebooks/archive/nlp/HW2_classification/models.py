import torch
from torch import nn
from layers import RNN, LSTM


class CNNModel(nn.Module):
    def __init__(self, emb_size, out_channels, dropout):
        super().__init__()
        self.emb = nn.Embedding(30000, emb_size, padding_idx=0)
        self.cnn1 = nn.Conv1d(emb_size, out_channels, kernel_size=3)
        self.cnn2 = nn.Conv1d(emb_size, out_channels, kernel_size=5)
        self.cnn3 = nn.Conv1d(emb_size, out_channels, kernel_size=7)
        self.head = nn.Linear(3 * out_channels, 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids, lenghts=None):
        emb = self.emb(input_ids)
        emb = emb.permute(0, 2, 1)
        x_1 = nn.ReLU()(self.cnn1(emb))
        x_2 = nn.ReLU()(self.cnn2(emb))
        x_3 = nn.ReLU()(self.cnn3(emb))
        x_1 = nn.MaxPool1d(x_1.shape[2])(x_1).squeeze(2)
        x_2 = nn.MaxPool1d(x_2.shape[2])(x_2).squeeze(2)
        x_3 = nn.MaxPool1d(x_3.shape[2])(x_3).squeeze(2)
        x = torch.cat([x_1, x_2, x_3], dim=1)
        x = self.dropout(x)
        x = self.head(x)
        return x


class RNNModel(nn.Module):
    def __init__(self, emb_size, hidden_size, dropout, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.emb = nn.Embedding(30000, emb_size)
        self.rnn = RNN(emb_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 2)

    def forward(self, x, lenghts):
        out = self.emb(x)
        out = self.rnn(out)
        ret = [out[i, lenghts[i] - 1, :].unsqueeze(0) for i in range(len(lenghts))]
        ret = torch.cat(ret, dim=0)
        ret = self.dropout(ret)
        ret = self.head(ret)
        return ret


class LSTMModel(nn.Module):
    def __init__(self, emb_size, hidden_size, dropout, out_gate=None, num_layers=1, bidirectional=False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.emb = nn.Embedding(30000, emb_size)
        self.lstm = LSTM(emb_size, hidden_size, out_gate, num_layers, bidirectional)
        self.dropout = nn.Dropout(dropout)
        mul = 2 if bidirectional else 1
        self.head = nn.Linear(hidden_size * mul, 2)

    def forward(self, x, lenghts):
        out = self.emb(x)
        out = self.lstm(out)
        ret = [out[i, lenghts[i] - 1, :].unsqueeze(0) for i in range(len(lenghts))]
        ret = torch.cat(ret, dim=0)
        ret = self.dropout(ret)
        ret = self.head(ret)
        return ret
