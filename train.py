import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from transformers import AutoTokenizer
import pickle
from tqdm import tqdm
import os

from src.data.dataset import MovieDataset
from src.models.classifier import GenreClassifier
from config import MODEL_PATH, LABEL_ENCODER_PATH, RAW_DATA_DIR

def train_model(model, train_loader, val_loader, device, epochs=5, learning_rate=2e-5):
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = torch.nn.BCELoss()
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        # Training
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        
        for batch in progress_bar:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({'training_loss': '{:.3f}'.format(loss.item())})
        
        avg_train_loss = total_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                outputs = model(input_ids, attention_mask)
                val_loss += criterion(outputs, labels).item()
        
        avg_val_loss = val_loss / len(val_loader)
        
        print(f'\nEpoch {epoch+1}:')
        print(f'Average training loss: {avg_train_loss:.3f}')
        print(f'Average validation loss: {avg_val_loss:.3f}')
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), MODEL_PATH)
            print(f'Model saved to {MODEL_PATH}')

def main():
    # تنظیمات
    BATCH_SIZE = 8  # کاهش سایز batch
    EPOCHS = 5
    LEARNING_RATE = 2e-5
    MAX_LEN = 512
    
    # تنظیم device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # خواندن داده‌ها
    csv_path = os.path.join(RAW_DATA_DIR, 'movies.csv')
    print(f'Loading data from {csv_path}')
    df = pd.read_csv(csv_path)
    
    # تبدیل ژانرها به فرمت مناسب
    mlb = MultiLabelBinarizer()
    genres_encoded = mlb.fit_transform([str(genres).split(',') for genres in df['genres']])
    
    # ذخیره label encoder
    print(f'Saving label encoder to {LABEL_ENCODER_PATH}')
    with open(LABEL_ENCODER_PATH, 'wb') as f:
        pickle.dump(mlb, f)
    
    # تقسیم داده‌ها
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        df['summary'].astype(str), 
        genres_encoded, 
        test_size=0.2, 
        random_state=42
    )
    
    # آماده‌سازی داده‌ها
    tokenizer = AutoTokenizer.from_pretrained('bert-base-multilingual-cased')
    
    train_dataset = MovieDataset(
        texts=train_texts,
        labels=train_labels,
        tokenizer=tokenizer,
        max_len=MAX_LEN
    )
    
    val_dataset = MovieDataset(
        texts=val_texts,
        labels=val_labels,
        tokenizer=tokenizer,
        max_len=MAX_LEN
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0  # برای جلوگیری از مشکلات مولتی‌تردینگ
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        num_workers=0
    )
    
    # ایجاد مدل
    model = GenreClassifier(n_genres=len(mlb.classes_)).to(device)
    
    # آموزش مدل
    print('Starting training...')
    train_model(model, train_loader, val_loader, device, EPOCHS, LEARNING_RATE)
    print('Training completed!')

if __name__ == '__main__':
    main()