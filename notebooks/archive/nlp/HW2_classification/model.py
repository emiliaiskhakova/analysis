import math
import torch
import torch.nn as nn
from transformers import BertConfig
from transformers import AutoModelForTokenClassification


class CosineAnnealingWithWarmupLR(torch.optim.lr_scheduler._LRScheduler):

    def __init__(self, optimizer, warmup_steps: int, max_steps: int):
        self.warmup = warmup_steps
        self.max_steps = max_steps
        super().__init__(optimizer)

    def get_lr(self):
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch):
        lr_factor = 0.5 * (1 + math.cos(math.pi * epoch / self.max_steps))
        lr_factor *= min(epoch / self.warmup, 1.0)
        return lr_factor


class FactorEmbeds(nn.Module):
    def __init__(self, input_size=28996, hid_size=128, output_size=768):
        super().__init__()
        self.pre_embed = nn.Embedding(input_size, hid_size, padding_idx=0)
        self.emb = nn.Linear(hid_size, output_size, bias=False)

    def forward(self, x):
        x = self.pre_embed(x)
        x = self.emb(x)
        return x


tags = ['B-LOC', 'B-MISC', 'B-ORG', 'B-PER', 'I-LOC', 'I-MISC', 'I-ORG', 'I-PER', 'O']
tag2id = {tag: i for i, tag in enumerate(tags)}
id2tag = {i: tag for tag, i in tag2id.items()}


# 768, 4, 12, 1892, 0.1, 0.1
class Model(nn.Module):
    def __init__(self, hidden_size=768, num_hidden_layers=6, num_attention_heads=8, intermediate_size=1024,
                 attention_probs_dropout_prob=0.1, hidden_dropout_prob=0.1):
        super().__init__()
        self.config = BertConfig(
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            intermediate_size=intermediate_size,
            label2id=tag2id,
            id2label=id2tag,
            attention_probs_dropout_prob=attention_probs_dropout_prob,
            hidden_dropout_prob=hidden_dropout_prob,
            vocab_size=28996,
        )
        self.id2label = id2tag
        self.bert = AutoModelForTokenClassification.from_config(self.config)
        self.bert.bert.embeddings.word_embeddings = FactorEmbeds(output_size=hidden_size)
        # self.bert.bert.embeddings.position_embeddings = PositionalEncoding(hidden_size)
        shared_self_attention = self.bert.bert.encoder.layer[0].attention.self

        for layer in self.bert.bert.encoder.layer:
            layer.attention.self = shared_self_attention
        # for i in range(num_hidden_layers):
        #    self.bert.bert.encoder.layer[i] = shared_self_attention

    def forward(self, input_ids, attention_mask=None):
        return self.bert(input_ids)
