from pathlib import Path

# مسیر اصلی پروژه
BASE_DIR = Path(__file__).parent.absolute()

# مسیرهای دیگر
DATA_DIR = BASE_DIR / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
MODELS_DIR = BASE_DIR / 'models'

# مسیر فایل‌های مدل
MODEL_PATH = MODELS_DIR / 'genre_classifier.pth'  # تغییر نام فایل مدل
LABEL_ENCODER_PATH = MODELS_DIR / 'label_encoder.pkl'

# ایجاد پوشه‌ها اگر وجود ندارند
for dir_path in [RAW_DATA_DIR, MODELS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)