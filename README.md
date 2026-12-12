# GCP MLOps Infrastructure with Terraform

Repository cá nhân triển khai và thực hành **MLOps / Infrastructure as Code (IaC)** trên **Google Cloud Platform (GCP)** bằng **Terraform**.

Dự án tự động hóa quá trình dựng hạ tầng Cloud an toàn (Private VPC, Cloud NAT, IAP SSH Tunnel, Least-Privilege IAM, Load Balancer) để phục vụ hai kịch bản workload ML/AI linh hoạt trên cùng một bộ mã nguồn Terraform:

1. **CPU ML Workload (mặc định):** Triển khai node CPU (`e2-medium`) để huấn luyện và benchmark mô hình **LightGBM** (phát hiện gian lận thẻ tín dụng trên tập dữ liệu ~285k giao dịch) với chi phí thấp.
2. **GPU LLM Serving (tùy chọn):** Chuyển đổi sang node GPU (`n1-standard-4` + `NVIDIA T4`) thông qua biến cấu hình để phục vụ mô hình ngôn ngữ lớn (ví dụ `google/gemma-4-E2B-it`) bằng **Docker + vLLM** sau **Cloud Load Balancing**.

---

## Kiến trúc hạ tầng

```text
Internet
   │
   ├──▶ External HTTP Load Balancer (Port 80 ──▶ 8000) ──┐
   │                                                      ▼
   └──▶ Identity-Aware Proxy (IAP TCP Port 22) ──▶ [ Private Subnet (10.0.0.0/24) ]
                                                    │  Compute Engine VM (No Public IP)
                                                    │  - CPU mode: Debian 12 + LightGBM stack
                                                    │  - GPU mode: Deep Learning VM + Docker/vLLM
                                                    │  - Least-Privilege Service Account
                                                    │
                                                    └──▶ Cloud Router + Cloud NAT ──▶ Internet (Egress)
```

### Các thành phần chính được quản lý bởi Terraform
- **VPC & Private Subnet (`ai-vpc`, `ai-private-subnet`):** Cô lập máy ảo Compute Engine không gắn Public IP, bật Private Google Access.
- **Cloud Router & Cloud NAT:** Cho phép VM trong Private Subnet tải package, dataset hoặc model weights từ Internet mà không mở inbound công khai.
- **Firewall Rules & IAP SSH:** Chỉ mở cổng `22` cho dải IP của Google IAP (`35.235.240.0/20`) và cổng `8000` cho GCP Load Balancer Health Check (`130.211.0.0/22`, `35.191.0.0/16`).
- **IAM Service Account (Least Privilege):** Cấp quyền tối thiểu `roles/logging.logWriter` và `roles/monitoring.metricWriter` cho VM.
- **Compute Engine Node:** Hỗ trợ cấu hình động giữa CPU (`gpu_count = 0`) và GPU (`gpu_count >= 1`) kèm startup script tự động cài đặt môi trường.
- **External HTTP Load Balancer:** Instance Group, Health Check (`/health`), Backend Service, URL Map, HTTP Proxy và Global Forwarding Rule phục vụ API inference.

---

## Cấu trúc thư mục

```text
.
├── README.md                 # Giới thiệu dự án và hướng dẫn triển khai
├── BENCHMARK.md              # Kết quả benchmark LightGBM & giám sát tài nguyên trên GCP
├── .env.example              # Mẫu biến môi trường cho Terraform (GCP)
├── benchmark.py              # Script huấn luyện & đo tốc độ inference LightGBM
├── benchmark_result.json     # Kết quả metrics benchmark đã ghi nhận
├── docs/
│   └── images/               # Ảnh chụp kết quả benchmark, CPU/RAM/Network và Billing
└── terraform/                # Mã nguồn Infrastructure as Code (GCP)
    ├── providers.tf          # Cấu hình Google Cloud provider
    ├── variables.tf          # Các biến cấu hình hạ tầng (project, region, CPU/GPU, model)
    ├── main.tf               # Định nghĩa VPC, NAT, Firewall, IAM, VM và Load Balancer
    ├── outputs.tf            # Outputs sau triển khai (IP, endpoint, lệnh SSH IAP)
    ├── user_data_cpu.sh      # Startup script cài đặt môi trường Python + LightGBM
    └── user_data_gpu.sh      # Startup script cài đặt Docker, NVIDIA Toolkit và vLLM
```

---

## Yêu cầu chuẩn bị

- Tài khoản **Google Cloud Platform (GCP)** đã bật Billing và kích hoạt API:
  ```bash
  gcloud services enable compute.googleapis.com iam.googleapis.com
  ```
- [Google Cloud CLI (`gcloud`)](https://cloud.google.com/sdk/docs/install)
- [Terraform](https://developer.hashicorp.com/terraform/downloads) (>= 1.5)

Xác thực tài khoản GCP trên máy local:
```bash
gcloud auth login
gcloud auth application-default login
gcloud config set project <YOUR_GCP_PROJECT_ID>
```

---

## Hướng dẫn triển khai

### 1. Triển khai hạ tầng CPU (Mặc định)

```bash
cd terraform
terraform init
export TF_VAR_project_id="<YOUR_GCP_PROJECT_ID>"
terraform apply
```

*(Trên Windows PowerShell, dùng `$env:TF_VAR_project_id="<YOUR_GCP_PROJECT_ID>"`.)*

Sau khi triển khai hoàn tất, Terraform sẽ trả về các output như `gpu_node_name`, `gpu_node_zone`, `iap_ssh_command`, `load_balancer_ip` và `api_endpoint`.

> **Lưu ý:** Ở chế độ CPU mặc định không chạy dịch vụ trên cổng `8000`, nên Load Balancer Health Check ở trạng thái `unhealthy` là hoàn toàn bình thường.

### 2. Kết nối SSH vào VM qua IAP và chạy Benchmark LightGBM

Kết nối vào máy ảo mà không cần Public IP:
```bash
gcloud compute ssh ai-gpu-node --zone=us-central1-a --tunnel-through-iap
```

Kiểm tra môi trường Python đã được startup script cài đặt:
```bash
python3 -c "import lightgbm, sklearn, pandas, numpy; print('OK')"
```

Tải tập dữ liệu **Credit Card Fraud Detection** từ Kaggle (yêu cầu cấu hình `~/.kaggle/kaggle.json`) và chạy [`benchmark.py`](benchmark.py):
```bash
mkdir -p ~/ml-benchmark
kaggle datasets download -d mlg-ulb/creditcardfraud --unzip -p ~/ml-benchmark/
python3 benchmark.py
```

### 3. Triển khai chế độ GPU + vLLM (Tùy chọn)

Khi GCP Project đã có quota GPU (`NVIDIA T4 GPUs`) và Hugging Face token (đã chấp nhận license của model), chỉ cần truyền thêm biến môi trường mà không phải chỉnh sửa mã Terraform:

```bash
cd terraform
export TF_VAR_project_id="<YOUR_GCP_PROJECT_ID>"
export TF_VAR_machine_type="n1-standard-4"
export TF_VAR_gpu_count=1
export TF_VAR_hf_token="<YOUR_HUGGINGFACE_TOKEN>"
terraform apply
```

Sau khi vLLM khởi động xong (khoảng 5–10 phút để tải image và model weights), có thể gọi OpenAI-compatible API qua `load_balancer_ip`:
```bash
curl -X POST http://<LOAD_BALANCER_IP>/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "google/gemma-4-E2B-it",
    "messages": [
      {"role": "user", "content": "Giải thích ngắn gọn Cloud NAT trên GCP."}
    ],
    "max_tokens": 150
  }'
```

---

## Tóm tắt kết quả Benchmark (CPU `e2-medium`)

| Metric | Kết quả |
|---|---|
| Thời gian load data (`creditcard.csv` — 284,807 dòng) | **3.04 s** |
| Thời gian training (`LGBMClassifier`) | **2.40 s** |
| AUC-ROC | **0.9517** |
| Accuracy | **99.89%** |
| F1-Score / Precision / Recall | **0.7273** / **0.6557** / **0.8163** |
| Inference latency (1 row) | **2.04 ms** |
| Inference throughput (batch 1,000 rows) | **347,937 rows/s** (~2.87 ms) |

Xem báo cáo chi tiết và hình ảnh giám sát CPU, RAM, Network, Billing tại [`BENCHMARK.md`](BENCHMARK.md).

---

## Ước tính chi phí & Dọn dẹp tài nguyên

Ước tính chi phí cho cấu hình CPU mặc định tại `us-central1`:
- Compute Engine (`e2-medium`): ~$0.033/giờ
- Cloud NAT: ~$0.044/giờ + egress data
- External HTTP Load Balancer: ~$0.008/giờ
- **Tổng ước tính:** **~$0.09/giờ**

Để tránh phát sinh chi phí khi không sử dụng (đặc biệt với Cloud NAT, External IP và GPU), luôn hủy toàn bộ hạ tầng sau khi hoàn tất:
```bash
cd terraform
terraform destroy
```
