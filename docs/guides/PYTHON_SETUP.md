# Hướng dẫn cài đặt môi trường Python thực hành

Bạn không cần cài đặt Python hay GPU để đọc toàn bộ bài giảng và dùng 25 playground trực quan trên website. Tuy nhiên, để tự chạy các file trong `examples/`, `solutions/` và `notebooks/`, hãy thiết lập môi trường `.venv` riêng biệt cho dự án.

## 1. Tạo virtual environment trên Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu bạn chỉ muốn chạy phần nền tảng và Machine Learning cơ bản trước:

```powershell
pip install -r requirements/base.txt -r requirements/ml.txt
```

## 2. Chạy một file Python mẫu

```powershell
.\.venv\Scripts\python.exe examples/machine-learning/ml-03.py
```

## 3. Mở và chạy Jupyter Notebook cục bộ

```powershell
# Nếu chưa cài JupyterLab riêng ngoài requirements.txt:
pip install jupyterlab
.\.venv\Scripts\python.exe -m jupyter lab
```

Hoặc mở trực tiếp file `.ipynb` trong VS Code và chọn kernel trỏ tới `.venv`.

## 4. Kiểm chứng toàn bộ code mẫu và notebook

```powershell
.\.venv\Scripts\python.exe scripts/verify_examples.py
.\.venv\Scripts\python.exe scripts/verify_notebooks.py --smoke
.\.venv\Scripts\python.exe -m pytest tests/python
```
