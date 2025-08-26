import torch
import pickle
from transformers import AutoTokenizer
import os
from src.models.classifier import GenreClassifier
from config import MODEL_PATH, LABEL_ENCODER_PATH
import hazm

def normalize_persian_text(text):
    """نرمال‌سازی متن فارسی"""
    normalizer = hazm.Normalizer()
    return normalizer.normalize(text)

def load_model_and_tokenizer():
    """بارگذاری مدل و tokenizer"""
    try:
        # چک کردن وجود فایل‌ها
        if not os.path.exists(LABEL_ENCODER_PATH):
            raise FileNotFoundError(f"Label encoder file not found at {LABEL_ENCODER_PATH}")
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

        print(f'Loading label encoder from {LABEL_ENCODER_PATH}')
        with open(LABEL_ENCODER_PATH, 'rb') as f:
            mlb = pickle.load(f)

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'Using device: {device}')

        print(f'Loading model from {MODEL_PATH}')
        model = GenreClassifier(n_genres=len(mlb.classes_))
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model = model.to(device)
        model.eval()

        print('Loading tokenizer...')
        tokenizer = AutoTokenizer.from_pretrained('bert-base-multilingual-cased')

        return model, tokenizer, mlb, device

    except Exception as e:
        print(f'Error in load_model_and_tokenizer: {str(e)}')
        raise

def predict_genres(text, model, tokenizer, mlb, device, threshold=0.3):  # کاهش threshold
    """پیش‌بینی ژانرهای فیلم"""
    try:
        # نرمال‌سازی متن فارسی
        if any('\u0600' <= c <= '\u06FF' for c in text):  # چک کردن حروف فارسی
            text = normalize_persian_text(text)
        
        print(f"\nProcessing text: {text}")  # چاپ متن پردازش شده

        # تبدیل متن به توکن
        encoding = tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=512,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )

        # انتقال به device
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)

        # پیش‌بینی
        with torch.no_grad():
            outputs = model(input_ids, attention_mask)
            predictions = outputs.cpu().numpy()

        print("\nRaw predictions:", predictions[0])  # چاپ پیش‌بینی‌های خام

        # تبدیل پیش‌بینی‌ها به ژانرها
        predicted_labels = (predictions > threshold).astype(int)
        genres = mlb.inverse_transform(predicted_labels)[0]

        # محاسبه اطمینان برای همه ژانرها
        confidences = {
            genre: float(score)
            for genre, score in zip(mlb.classes_, predictions[0])
        }

        # مرتب‌سازی بر اساس اطمینان
        sorted_confidences = sorted(confidences.items(), key=lambda x: x[1], reverse=True)

        return genres, sorted_confidences

    except Exception as e:
        print(f'Error in predict_genres: {str(e)}')
        raise

def main():
    try:
        model, tokenizer, mlb, device = load_model_and_tokenizer()
        
        while True:
            print("\nلطفاً خلاصه فیلم را وارد کنید (یا 'exit' برای خروج):")
            text = input().strip()
            
            if text.lower() == 'exit':
                break
            
            if not text:
                print("لطفاً متن را وارد کنید!")
                continue
            
            # پیش‌بینی ژانرها
            genres, confidences = predict_genres(text, model, tokenizer, mlb, device)
            
            # نمایش نتایج
            print("\nپیش‌بینی‌های مدل (به ترتیب اطمینان):")
            for genre, confidence in confidences[:5]:  # نمایش 5 ژانر برتر
                print(f"{genre}: {confidence:.2%}")
            
            print("\nژانرهای پیشنهادی (با اطمینان بالای 30%):")
            predicted_genres = [genre for genre, conf in confidences if conf > 0.3]
            if predicted_genres:
                print(", ".join(predicted_genres))
            else:
                print("هیچ ژانری با اطمینان کافی پیش‌بینی نشد.")

    except Exception as e:
        print(f'Error in main: {str(e)}')

if __name__ == '__main__':
    main()