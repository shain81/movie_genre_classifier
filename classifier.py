import torch
import torch.nn as nn
from transformers import AutoModel

class GenreClassifier(nn.Module):
    """
    مدل طبقه‌بندی ژانر فیلم با استفاده از BERT
    """
    def __init__(self, n_genres, bert_model="bert-base-multilingual-cased"):
        super(GenreClassifier, self).__init__()
        self.bert = AutoModel.from_pretrained(bert_model)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Sequential(
            nn.Linear(self.bert.config.hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, n_genres),
            nn.Sigmoid()
        )
        
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        pooled_output = outputs.last_hidden_state[:, 0, :]
        pooled_output = self.dropout(pooled_output)
        return self.classifier(pooled_output)
    
    def save(self, path):
        """ذخیره مدل"""
        torch.save(self.state_dict(), path)
    
    @classmethod
    def load(cls, path, n_genres, device='cpu'):
        """بارگذاری مدل"""
        model = cls(n_genres=n_genres)
        model.load_state_dict(torch.load(path, map_location=device))
        return model