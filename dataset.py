import torch
from torch.utils.data import Dataset
import numpy as np

class MovieDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=512):
        """
        Args:
            texts: لیست یا سری pandas از متن‌ها
            labels: آرایه numpy از برچسب‌ها
            tokenizer: توکنایزر BERT
            max_len: حداکثر طول متن
        """
        self.texts = texts.values if hasattr(texts, 'values') else texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            text = str(self.texts[idx])
            label = self.labels[idx]

            encoding = self.tokenizer.encode_plus(
                text,
                add_special_tokens=True,
                max_length=self.max_len,
                padding='max_length',
                truncation=True,
                return_attention_mask=True,
                return_tensors='pt'
            )

            return {
                'input_ids': encoding['input_ids'].flatten(),
                'attention_mask': encoding['attention_mask'].flatten(),
                'labels': torch.FloatTensor(label)
            }
        else:
            # برای batch processing
            texts = [str(self.texts[i]) for i in idx]
            labels = [self.labels[i] for i in idx]

            encodings = self.tokenizer.batch_encode_plus(
                texts,
                add_special_tokens=True,
                max_length=self.max_len,
                padding='max_length',
                truncation=True,
                return_attention_mask=True,
                return_tensors='pt'
            )

            return {
                'input_ids': encodings['input_ids'],
                'attention_mask': encodings['attention_mask'],
                'labels': torch.FloatTensor(labels)
            }