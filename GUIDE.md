# HƯỚNG DẪN SỬ DỤNG
## Paper Print Quality — Random Forest Regression

---

## 1. Cài đặt

Mở Terminal tại folder `Paper_Print_Quality_RF`, chạy:
```
pip install -r requirements.txt
pip install streamlit
```

> Nếu chưa biết mở Terminal: nhấp phải vào folder → "Open in Terminal"

---

## 2. Chạy Web App

Trong Terminal, chạy 1 trong 2 lệnh sau (lệnh nào được thì dùng):

```
python -m streamlit run app.py
```

Nếu báo lỗi "Python was not found", dùng lệnh này:
```
py -m streamlit run app.py
```

Sau vài giây, trình duyệt tự mở. Nếu không, mở trình duyệt gõ:
```
http://localhost:8501
```

> Tắt app: nhấn `Ctrl + C` trên Terminal

---

## 3. Chuẩn bị dữ liệu

File Excel (`.xlsx`) cần có các cột:

| Cột | Ý nghĩa |
|-----|---------|
| Lpaper | Độ sáng giấy |
| apaper | Tọa độ màu a* |
| bpaper | Tọa độ màu b* |
| W | Độ trắng |
| YI | Chỉ số vàng |
| Gloss | Độ bóng |
| Thickness | Độ dày |
| Brightness | Độ sáng ISO |
| Gamut Volume | Chất lượng in (cột cần dự đoán) |

---

## 4. Các bước trên Web App

**Bước 1 — Upload file**
Cột trái → "Browse files" → chọn file Excel

**Bước 2 — Chọn cột**
- **Cột đầu vào:** Giữ `Ctrl` + click chọn các cột tính chất giấy
- **Cột mục tiêu:** Chọn cột chất lượng in

**Bước 3 — Bấm "CHẠY PHÂN TÍCH"**
Chờ 1-3 phút.

**Bước 4 — Xem kết quả**
Tab "Kết quả" → xem chỉ số, biểu đồ, feature importance

**Bước 5 — Dự đoán** (tùy chọn)
Tab "Dự đoán" → nhập số liệu → "Dự đoán"

---

## 5. Đọc kết quả

### Chỉ số
| Chỉ số | Ý nghĩa | Tốt nếu |
|--------|---------|---------|
| R² | % dữ liệu được giải thích | > 0.8 |
| MAPE | Sai số % | < 10% |
| RMSE | Sai số dự đoán | càng nhỏ càng tốt |

### Feature Importance
Cho biết tính chất giấy nào ảnh hưởng nhiều nhất đến chất lượng in. VD:
```
W (Whiteness): 77%  ← Quan trọng nhất
Lpaper:        10%
Gloss:          5%
```

### Biểu đồ
| Biểu đồ | Mục đích |
|---------|----------|
| Correlation Heatmap | Các cột có tương quan không |
| Actual vs Predicted | Dự đoán gần thực tế không |
| Residual Plot | Sai số có đều không |
| Scatter | Từng tính chất ảnh hưởng thế nào |

---

*Cần hỗ trợ? Liên hệ người đã gửi folder này.*
