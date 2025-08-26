import hazm
import re

class TextPreprocessor:
    """
    کلاس پیش‌پردازش متن برای زبان‌های فارسی و انگلیسی
    """
    def __init__(self):
        self.persian_normalizer = hazm.Normalizer()
    
    def preprocess_persian(self, text):
        """پیش‌پردازش متن فارسی"""
        text = self.persian_normalizer.normalize(text)
        # حذف کاراکترهای اضافی
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def preprocess_english(self, text):
        """پیش‌پردازش متن انگلیسی"""
        # تبدیل به حروف کوچک
        text = text.lower()
        # حذف کاراکترهای اضافی
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def detect_language(self, text):
        """تشخیص زبان متن (فارسی یا انگلیسی)"""
        # یک الگوریتم ساده برای تشخیص زبان
        persian_chars = len(re.findall(r'[\u0600-\u06FF]', text))
        english_chars = len(re.findall(r'[a-zA-Z]', text))
        return 'fa' if persian_chars > english_chars else 'en'
    
    def preprocess(self, text):
        """پیش‌پردازش اصلی با تشخیص خودکار زبان"""
        lang = self.detect_language(text)
        if lang == 'fa':
            return self.preprocess_persian(text)
        return self.preprocess_english(text)