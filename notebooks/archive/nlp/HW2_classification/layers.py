import torch
from torch import nn


class RNN(nn.Module):
    def __init__(self, input_size, hidden_size, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.linear = nn.Linear(input_size + hidden_size, hidden_size)
        self.nonlinear = nn.Tanh()
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x, hx=None):
        if hx is None:
            hx = torch.zeros((x.shape[0], x.shape[1], self.hidden_size), dtype=x.dtype, device=x.device)
        for i in range(x.shape[1]):
            out = torch.cat([hx[:, max(i - 1, 0), :], x[:, i, :]], dim=1)
            out = self.linear(out)
            out = self.nonlinear(out)
            hx[:, i, :] = out
        return hx


class LSTMBase(nn.Module):
    def __init__(self, input_size, hidden_size, out_gate=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hidden_size = hidden_size
        self.linear_f = nn.Linear(input_size + hidden_size, hidden_size)
        self.linear_i = nn.Linear(input_size + hidden_size, hidden_size)
        self.linear_o = nn.Linear(input_size + hidden_size, hidden_size)
        self.linear_c = nn.Linear(input_size + hidden_size, hidden_size)
        self.out_gate = out_gate
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()

    def forward(self, x):
        hx = torch.zeros((x.shape[0], x.shape[1], self.hidden_size), dtype=x.dtype, device=x.device)
        cx = torch.zeros((x.shape[0], self.hidden_size), dtype=x.dtype, device=x.device)
        for iter in range(x.shape[1]):
            out = torch.cat([hx[:, max(iter - 1, 0), :], x[:, iter, :]], dim=1)
            f = self.linear_f(out)
            f = self.sigmoid(f)
            i = self.linear_i(out)
            i = self.sigmoid(i)
            o = self.linear_o(out)
            o = self.sigmoid(o)
            if self.out_gate == 1:
                f = torch.ones_like(f)
            if self.out_gate == 2:
                i = torch.ones_like(i)
            if self.out_gate == 3:
                o = torch.ones_like(o)
            c = self.linear_c(out)
            c = self.tanh(c)
            cx = f * cx + i * c
            hx[:, iter, :] = o * self.tanh(cx)
        return hx


class LSTMBidirectional(nn.Module):
    def __init__(self, input_size, hidden_size, out_gate=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.forward_lstm = LSTMBase(input_size, hidden_size)
        self.backward_lstm = LSTMBase(input_size, hidden_size)

    def forward(self, x):
        h_f = self.forward_lstm(x)
        h_b = self.backward_lstm(torch.flip(x, [1]))
        h_b = torch.flip(h_b, [1])
        h = torch.cat([h_f, h_b], dim=2)
        return h


class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, out_gate=None, num_layers=1, bidirectional=False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        layer = LSTMBidirectional if bidirectional else LSTMBase
        layers = []
        for i in range(num_layers):
            layers.append(layer(input_size, hidden_size, out_gate))
            input_size = hidden_size
        self.lstm = nn.Sequential(*layers)

    def forward(self, x):
        return self.lstm(x)
