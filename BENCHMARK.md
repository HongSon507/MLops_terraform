# Kết quả Benchmark LightGBM & Giám sát Tài nguyên trên GCP

Tài liệu ghi nhận kết quả thực nghiệm triển khai mô hình **LightGBM** trên hạ tầng Google Cloud Platform (GCP) được khởi tạo tự động bằng Terraform.

## Cấu hình môi trường thử nghiệm
- **Cloud Provider:** Google Cloud Platform (GCP)
- **Region / Zone:** `us-central1` / `us-central1-a`
- **Compute Instance:** `e2-medium` (2 vCPU, 4 GB RAM, Debian 12)
- **Network & Security:** Private Subnet (không có Public IP), outbound qua Cloud NAT, truy cập quản trị qua IAP SSH Tunnel.
- **Dataset:** Credit Card Fraud Detection (Kaggle) — 284,807 dòng, 31 thuộc tính, bài toán phân loại nhị phân phát hiện giao dịch gian lận.

---

## 1. Hiệu năng huấn luyện và suy luận LightGBM

| Metric | Kết quả | Ghi chú |
|---|:---:|---|
| **Thời gian load data** | **3.04 s** | Đọc `creditcard.csv` (144 MB) vào Pandas DataFrame |
| **Thời gian training** | **2.40 s** | `LGBMClassifier` (`early_stopping = 20 rounds`, `n_jobs = -1`) |
| **Best iteration** | **1** | Đạt AUC cực đại trên tập validation |
| **AUC-ROC** | **0.9517** | Khả năng phân tách lớp gian lận tốt trên dữ liệu mất cân bằng |
| **Accuracy** | **0.9989** | Độ chính xác 99.89% |
| **F1-Score** | **0.7273** | Cân bằng giữa Precision và Recall |
| **Precision** | **0.6557** | Tỷ lệ dự đoán gian lận chính xác |
| **Recall** | **0.8163** | Phát hiện 81.63% tổng số giao dịch gian lận thực tế |
| **Inference latency (1 row)** | **2.04 ms** | Trung bình qua 100 lần đo sau warm-up |
| **Inference throughput (1,000 rows)** | **347,937.2 rows/s** | Xử lý batch 1,000 dòng trong **2.87 ms** |

### Output chạy [`benchmark.py`](benchmark.py)

![Kết quả Benchmark](docs/images/benchmark_output.png)

### Dữ liệu xuất ra [`benchmark_result.json`](benchmark_result.json)

```json
{
    "load_data_time_s": 3.0421,
    "training_time_s": 2.3986,
    "best_iteration": 1,
    "auc_roc": 0.9517,
    "accuracy": 0.9989,
    "f1_score": 0.7273,
    "precision": 0.6557,
    "recall": 0.8163,
    "inference_latency_1_row_ms": 2.0409,
    "inference_throughput_rows_per_s": 347937.18,
    "batch_1000_time_ms": 2.87
}
```

---

## 2. Giám sát tài nguyên hệ thống

### CPU Usage (`top`)
- Instance sử dụng 2 vCPU (`e2-medium`).
- Load average ổn định ở mức thấp (~0.01–0.02) khi nhàn rỗi; khi huấn luyện, LightGBM tận dụng đa luồng hiệu quả với `n_jobs=-1`.

![CPU Usage](docs/images/top_cpu_usage.png)

### RAM Usage (`free -h`)
- Tổng RAM khả dụng: **3.8 GiB**.
- Sau khi chạy xong: **520 MiB used**, **2.5 GiB free**, **1.1 GiB buff/cache**, không sử dụng Swap (0 B). Đỉnh điểm khi nạp DataFrame đạt khoảng ~1.2 GiB.

![RAM Usage](docs/images/free_ram_usage.png)

### Network Usage (`ip -s link`)
- Giao diện mạng `ens4`:
  - **RX:** ~327 MB (tải thư viện Python và dataset 144 MB từ Kaggle).
  - **TX:** ~1.3 MB.
  - **Errors / Dropped:** 0 — kết nối egress qua Cloud NAT ổn định.

![Network Usage](docs/images/network_usage.png)

---

## 3. Theo dõi chi phí (GCP Billing Reports)

- Báo cáo Billing trong ngày ghi nhận phiên hoạt động của hạ tầng (GCP thường có độ trễ vài giờ trước khi tổng hợp đầy đủ số liệu chi phí).
- Với cấu hình `e2-medium` (~$0.0335/giờ) kết hợp Cloud NAT và Load Balancer, tổng chi phí vận hành ước tính khoảng **~$0.09/giờ**.

![GCP Billing Reports](docs/images/gcp_billing_reports.png)

---

## 4. Nhận xét tổng quan

- **Tốc độ xử lý nhanh trên CPU phổ thông:** Nạp 284,807 dòng dữ liệu trong 3.04 giây và huấn luyện xong trong 2.40 giây trên máy ảo 2 vCPU / 4 GB RAM.
- **Đáp ứng tốt yêu cầu real-time inference:** Độ trễ dự đoán 1 bản ghi chỉ 2.04 ms và thông lượng batch đạt gần 348k dòng/giây.
- **Tối ưu chi phí cho dữ liệu dạng bảng (Tabular ML):** Với các bài toán dữ liệu dạng bảng sử dụng LightGBM, triển khai trên CPU Cloud kết hợp Terraform mang lại hiệu năng cao với chi phí thấp hơn nhiều so với hạ tầng GPU.
