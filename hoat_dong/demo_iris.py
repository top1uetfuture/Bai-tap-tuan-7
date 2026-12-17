"""Hoạt động cuối buổi (Slide 83): Demo phân loại hoa Iris bằng scikit-learn.

Thông tin sinh viên:
- Họ và tên : Lê Hải Phong
- MSV       : 26022969
- Lớp       : AI4
- Học phần  : UET.AI2010 - Buổi 8 (Tuần 7)

Yêu cầu:
- Chạy k-NN và MLP bằng scikit-learn trên bộ dữ liệu hoa Iris.
- So sánh độ chính xác trên tập kiểm tra (kèm kiểm tra chéo 5 phần, ma trận nhầm lẫn
  và đối chiếu thêm với Cây quyết định độ sâu 3).

Chạy từ thư mục gốc:
    python hoat_dong/demo_iris.py
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

TEN_LOAI = ["setosa", "versicolor", "virginica"]


def dem_tham_so(ten, mo_hinh, so_mau_train):
    if ten.startswith("MLP"):
        mlp = mo_hinh[-1]
        tong = sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)
        return f"{tong} trong so"
    if ten.startswith("k-NN"):
        return f"0 (luu {so_mau_train} mau)"
    return f"{mo_hinh.tree_.node_count} nut"


def main():
    print("=" * 72)
    print("HOAT DONG BUOI 8: PHAN LOAI HOA IRIS BANG SCIKIT-LEARN")
    print("Sinh vien: Le Hai Phong | MSV: 26022969 | Lop: AI4")
    print("=" * 72)

    df = pd.read_csv("data/iris.csv")
    dac_trung = list(df.columns[:4])
    X = df[dac_trung].to_numpy()
    y = df["nhan"].to_numpy()

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    print(f"\nTong so mau: {len(X)} | Train: {len(X_tr)} | Test: {len(X_te)}")
    print(f"Dac trung  : {', '.join(dac_trung)}")

    # Sử dụng Pipeline để StandardScaler chỉ học thống kê trên tập huấn luyện
    models = {
        "k-NN (k=5, khong chuan hoa)": KNeighborsClassifier(n_neighbors=5),
        "k-NN (k=5, co chuan hoa)": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5)
        ),
        "MLP (16, 8) + chuan hoa": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0),
        ),
        "Cay quyet dinh (depth=3)": DecisionTreeClassifier(
            max_depth=3, random_state=0
        ),
    }

    print("\n1. BANG SO SANH DO CHINH XAC VA THOI GIAN HUAN LUYEN")
    print("-" * 82)
    print(
        f"{'Mo hinh':28s} {'Train':>7s} {'Test':>7s} {'CV 5-fold':>16s} {'Thoi gian':>10s}  Tham so"
    )
    print("-" * 82)

    for ten, mo_hinh in models.items():
        t0 = time.perf_counter()
        mo_hinh.fit(X_tr, y_tr)
        thoi_gian_ms = (time.perf_counter() - t0) * 1000.0

        train_acc = mo_hinh.score(X_tr, y_tr)
        test_acc = mo_hinh.score(X_te, y_te)
        cv_scores = cross_val_score(mo_hinh, X, y, cv=5)
        tham_so = dem_tham_so(ten, mo_hinh, len(X_tr))

        print(
            f"{ten:28s} {train_acc:7.3f} {test_acc:7.3f} "
            f"{cv_scores.mean():7.3f} +/-{cv_scores.std():.3f} "
            f"{thoi_gian_ms:8.1f}ms  {tham_so}"
        )

    print("\n2. MA TRAN NHAM LAN & BAO CAO PHAN LOAI TREN TAP TEST")
    print("-" * 82)
    for ten in (
        "k-NN (k=5, khong chuan hoa)",
        "k-NN (k=5, co chuan hoa)",
        "MLP (16, 8) + chuan hoa",
    ):
        pred = models[ten].predict(X_te)
        acc = accuracy_score(y_te, pred)
        cm = confusion_matrix(y_te, pred)

        print(f"\n>>> {ten} | Test accuracy = {acc:.3f}")
        print(pd.DataFrame(cm, index=TEN_LOAI, columns=TEN_LOAI).to_string())

        vi_tri_sai = np.flatnonzero(pred != y_te)
        if len(vi_tri_sai) == 0:
            print("  Khong co mau nao du doan sai.")
        else:
            for idx in vi_tri_sai:
                print(
                    f"  Mau sai: {X_te[idx]} | That = {TEN_LOAI[y_te[idx]]} "
                    f"| Du doan = {TEN_LOAI[pred[idx]]}"
                )

    print("\nBao cao chi tiet (Precision / Recall / F1) cua MLP (16, 8):")
    mlp_pred = models["MLP (16, 8) + chuan hoa"].predict(X_te)
    print(classification_report(y_te, mlp_pred, target_names=TEN_LOAI, digits=3))

    print("3. KHAO SAT ANH HUONG CUA k TRONG k-NN (CO CHUAN HOA)")
    print("-" * 82)
    for k in (1, 3, 5, 7, 9, 11, 15, 25):
        pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
        pipe.fit(X_tr, y_tr)
        print(
            f"  k = {k:2d} | Train = {pipe.score(X_tr, y_tr):.3f} "
            f"| Test = {pipe.score(X_te, y_te):.3f}"
        )

    print("\n4. LUAT NEU-THI HOC DUOC TU CAY QUYET DINH (DOI CHIEU HE CHUYEN GIA)")
    print("-" * 82)
    print(export_text(models["Cay quyet dinh (depth=3)"], feature_names=dac_trung))


if __name__ == "__main__":
    main()
