# Bài tập Tuần 7 – Buổi 8: AI hoạt động như thế nào?

- **Họ và tên:** Lê Hải Phong
- **MSV:** 26022969
- **Lớp:** AI4
- **Học phần:** UET.AI2010
- **GitHub:** https://github.com/top1uetfuture/Bai-tap-tuan-7

## Nội dung nộp

- [`BAI_LAM.md`](BAI_LAM.md): bài làm slide 83 – trả lời câu hỏi thảo luận, kết quả demo Iris, so sánh các phương pháp.
- [`hoat_dong/demo_iris.py`](hoat_dong/demo_iris.py): demo k-NN và MLP phân loại hoa Iris bằng scikit-learn.
- [`hoat_dong/ket_qua.txt`](hoat_dong/ket_qua.txt): kết quả chạy thật của demo.

## Cấu trúc thư mục

```
BAI_LAM.md         bài làm chính
README.md          tệp này
requirements.txt   thư viện cần cài
gen_data.py        sinh lại dữ liệu (seed cố định)
data/              iris.csv, diem_thi.csv, khach_hang.csv
code/              14 tệp .py minh họa theo thứ tự slide
hoat_dong/         demo_iris.py, ket_qua.txt
```

## Cách chạy

Yêu cầu Python 3. Chạy từ thư mục gốc:

```
pip install -r requirements.txt
python hoat_dong/demo_iris.py
python code/01_linreg.py
```
