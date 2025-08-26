import pandas as pd
import random

# ژانرهای استاندارد
GENRES = [
    'action', 'drama', 'comedy', 'thriller', 'romance',
    'horror', 'sci-fi', 'fantasy', 'mystery', 'crime',
    'adventure', 'family', 'documentary'
]

# نمونه خلاصه‌ها برای هر ژانر
MOVIE_DATA = [
    {
        'summary': 'یک مامور سابق پلیس که همسرش را در یک عملیات از دست داده، حالا باید برای نجات دخترش که توسط یک گروه خلافکار ربوده شده وارد عمل شود',
        'genres': 'action,thriller,crime'
    },
    {
        'summary': 'سارا، دانشجوی هنر، در یک روز بارانی پاییزی در کافه دانشگاه با امیر، استاد جوان ادبیات آشنا می‌شود',
        'genres': 'romance,drama'
    },
    {
        'summary': 'In the year 2157, a team of scientists discovers a mysterious signal coming from a distant galaxy',
        'genres': 'sci-fi,adventure'
    },
    {
        'summary': 'رضا، یک پدر چهل ساله، برای نزدیک شدن به فرزندانش تصمیم می‌گیرد شغلش را تغییر دهد',
        'genres': 'comedy,family,drama'
    },
    {
        'summary': 'Detective Sarah Mitchell investigates a series of mysterious disappearances in a small coastal town',
        'genres': 'mystery,crime,thriller'
    },
    {
        'summary': 'گروهی از دوستان برای تعطیلات به یک ویلای قدیمی می‌روند اما با اتفاقات عجیبی روبرو می‌شوند',
        'genres': 'horror,mystery'
    },
    {
        'summary': 'A young wizard discovers his magical powers and must learn to control them at a special school',
        'genres': 'fantasy,adventure,family'
    },
    {
        'summary': 'مستندی درباره زندگی حیات وحش در جنگل‌های آمازون و تلاش برای حفظ این اکوسیستم',
        'genres': 'documentary'
    },
    {
        'summary': 'دو کارآگاه باید معمای قتل‌های زنجیره‌ای که در شهر رخ داده را حل کنند',
        'genres': 'crime,mystery,thriller'
    },
    {
        'summary': 'A family moves into a new house only to discover it is haunted by ancient spirits',
        'genres': 'horror,mystery'
    }
]

def create_dataset(n_samples=100):
    """ایجاد دیتاست با تکرار و ترکیب نمونه‌های موجود"""
    data = []
    
    # اضافه کردن نمونه‌های اصلی
    data.extend(MOVIE_DATA)
    
    # تولید نمونه‌های بیشتر با ترکیب موجود
    while len(data) < n_samples:
        # انتخاب یک نمونه تصادفی
        sample = random.choice(MOVIE_DATA)
        
        # کمی تغییر در ژانرها
        genres = sample['genres'].split(',')
        if len(genres) > 1 and random.random() > 0.5:
            genres = genres[:-1]  # حذف یک ژانر
        elif random.random() > 0.7:
            new_genre = random.choice([g for g in GENRES if g not in genres])
            genres.append(new_genre)
        
        data.append({
            'summary': sample['summary'],
            'genres': ','.join(genres)
        })
    
    # تبدیل به DataFrame
    df = pd.DataFrame(data)
    
    # ذخیره به CSV
    df.to_csv('data/raw/movies.csv', index=False, encoding='utf-8')
    print(f'فایل CSV با {len(df)} نمونه در data/raw/movies.csv ایجاد شد.')
    
    # نمایش نمونه‌ها
    print("\nنمونه داده‌ها:")
    print(df.head())
    
    # نمایش آمار ژانرها
    print("\nتعداد فیلم‌ها در هر ژانر:")
    genre_counts = {}
    for genres_str in df['genres']:
        for genre in genres_str.split(','):
            genre_counts[genre] = genre_counts.get(genre, 0) + 1
    
    for genre, count in sorted(genre_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"{genre}: {count}")
    
    return df

if __name__ == '__main__':
    df = create_dataset(100)