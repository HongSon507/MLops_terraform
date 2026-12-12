import os
import time
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score, precision_score, recall_score
)

DATA_PATH = os.path.expanduser("~/ml-benchmark/creditcard.csv")
OUTPUT_PATH = os.path.expanduser("~/ml-benchmark/benchmark_result.json")

print(f"[*] 1. Đang load dataset từ {DATA_PATH}...")
t_start = time.perf_counter()
df = pd.read_csv(DATA_PATH)
load_time = time.perf_counter() - t_start
print(f"    Load data hoàn tất: {load_time:.2f} giây (Shape: {df.shape})")

# Tách features và target
X = df.drop(columns=["Class"])
y = df["Class"]

# Tách train/test (80/20, stratify theo target)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n[*] 2. Bắt đầu huấn luyện LightGBM...")
model = lgb.LGBMClassifier(
    n_estimators=200,
    learning_rate=0.05,
    random_state=42,
    n_jobs=-1
)

t_start = time.perf_counter()
model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    eval_metric="auc",
    callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)]
)
train_time = time.perf_counter() - t_start
best_iter = getattr(model, "best_iteration_", 200)
print(f"    Training hoàn tất: {train_time:.2f} giây (Best iteration: {best_iter})")

print("\n[*] 3. Đánh giá mô hình trên tập test...")
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

auc_roc = float(roc_auc_score(y_test, y_proba))
accuracy = float(accuracy_score(y_test, y_pred))
f1 = float(f1_score(y_test, y_pred))
precision = float(precision_score(y_test, y_pred))
recall = float(recall_score(y_test, y_pred))

print("\n[*] 4. Đo benchmark inference...")
# Warm-up
single_row = X_test.iloc[0:1]
for _ in range(10):
    model.predict(single_row)

# Inference Latency (1 dòng) - đo trung bình 100 lần
n_runs = 100
latencies = []
for _ in range(n_runs):
    t0 = time.perf_counter()
    model.predict(single_row)
    latencies.append(time.perf_counter() - t0)
latency_1_row_ms = float(np.mean(latencies) * 1000)

# Inference Throughput (1000 dòng)
sample_1000 = X_test.iloc[:1000]
t0 = time.perf_counter()
model.predict(sample_1000)
batch_time = time.perf_counter() - t0
throughput_1000_rows = float(1000 / batch_time)
batch_time_ms = float(batch_time * 1000)

# Tổng hợp kết quả
results = {
    "load_data_time_s": round(load_time, 4),
    "training_time_s": round(train_time, 4),
    "best_iteration": int(best_iter),
    "auc_roc": round(auc_roc, 4),
    "accuracy": round(accuracy, 4),
    "f1_score": round(f1, 4),
    "precision": round(precision, 4),
    "recall": round(recall, 4),
    "inference_latency_1_row_ms": round(latency_1_row_ms, 4),
    "inference_throughput_rows_per_s": round(throughput_1000_rows, 2),
    "batch_1000_time_ms": round(batch_time_ms, 2)
}

# Ghi ra file JSON
with open(OUTPUT_PATH, "w") as f:
    json.dump(results, f, indent=4)
print(f"\n[+] Đã lưu toàn bộ kết quả ra file: {OUTPUT_PATH}")

# In bảng kết quả markdown
print("\n" + "="*50)
print("             KẾT QUẢ BENCHMARK")
print("="*50)
print(f"| Metric | Kết quả |")
print(f"|---|---|")
print(f"| Thời gian load data | {load_time:.2f} s |")
print(f"| Thời gian training | {train_time:.2f} s |")
print(f"| Best iteration | {best_iter} |")
print(f"| AUC-ROC | {auc_roc:.4f} |")
print(f"| Accuracy | {accuracy:.4f} |")
print(f"| F1-Score | {f1:.4f} |")
print(f"| Precision | {precision:.4f} |")
print(f"| Recall | {recall:.4f} |")
print(f"| Inference latency (1 row) | {latency_1_row_ms:.2f} ms |")
print(f"| Inference throughput (1000 rows) | {throughput_1000_rows:.1f} rows/s ({batch_time_ms:.1f} ms) |")
print("="*50)
