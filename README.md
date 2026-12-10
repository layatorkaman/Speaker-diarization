# سامانه تشخیص گویندگان

این پروژه یک API مبتنی بر FastAPI است که با استفاده از مدل ارائه‌شده در کتابخانه pyannote.audio، گویندگان فایل صوتی را از یکدیگر تفکیک کرده و زمان شروع و پایان صحبت هر گوینده را مشخص می‌کند.
## اجرا

pip install -r requirements.txt
uvicorn app.main:app --reload


مستندات API:
http://127.0.0.1:8000/docs

## اجرای تست‌ها
python -m pytest -v
