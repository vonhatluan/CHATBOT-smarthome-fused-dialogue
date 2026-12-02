# SmartHome-FusedDialogue - Hệ thống Hội thoại lai Thông minh Đa lượt (Unified TOD + ODD)

Hệ thống hội thoại thông minh đa lượt hợp nhất **Task-Oriented Dialogue (TOD)** và **Open-Domain Dialogue (ODD)** phục vụ ứng dụng **Nhà thông minh (Smart Home)**, được nghiên cứu và đánh giá thực nghiệm trên hai bộ dữ liệu chuẩn quốc tế (**FusedChat**, **SalesBot**) cùng tập thích ứng miền tiếng Việt (**SmartHome-FusedVN**).

## Tính năng chính

- **Bộ phân tuyến chế độ theo ngữ cảnh (`Mode Router`)**: Phân biệt tuần tự (`autoregressive`) 3 chế độ `ODD`, `TRANSITION` và `TOD`, chống kích hoạt nhầm các câu kể chuyện chứa từ khóa thiết bị (*hard-negative filtering*).
- **Theo dõi trạng thái liên chế độ (`Inter-Mode DST`)**:
  - Giải quyết đại từ đồng tham chiếu & tỉnh lược xuyên qua các lượt trò chuyện phiếm (`"nóng quá ở phòng khách"` → `"bật cái đó lên 24 độ"`).
  - Hỗ trợ xác nhận/từ chối lời đề nghị chủ động (`pending_offer` theo mô hình SalesBot).
  - Hỗ trợ điều chỉnh tham số tương đối theo trạng thái thật (`"tăng thêm 2 độ"`), lệnh theo lô toàn nhà (`"tắt hết đèn đi"`), và ghi nhớ tên người dùng.
- **Kiểm soát ảo giác (`Grounded Guardrail`)**: Kiểm chứng toàn bộ giá trị nhiệt độ (`°C`), độ sáng/độ mở (`%`) và trạng thái thiết bị trước khi phản hồi.
- **Giao diện khung chat tối giản (`src/app.py`) & REST API (`src/api_server.py`)**: Tách biệt hoàn toàn khung chat khỏi giao diện điều khiển app Nhà thông minh; ứng dụng Smart Home giao tiếp qua `POST /api/chat`.

## Cấu trúc mã nguồn & dữ liệu

```text
├── data/
│   ├── smarthome_fused_vn.json   # 420 phiên hội thoại SmartHome tiếng Việt
│   ├── train.jsonl / val.jsonl / test.jsonl
│   └── dataset_stats.json
├── results/
│   ├── experiment_summary.json
│   ├── external_benchmark_summary.json
│   ├── mode_classifier.joblib
│   └── figures/                  # Các biểu đồ kết quả & sơ đồ kiến trúc (300 DPI)
├── src/
│   ├── setup_external_data.py    # Tải tự động dữ liệu gốc FusedChat & SalesBot
│   ├── external_benchmarks.py    # Đánh giá trên FusedChat (1.000 test) & SalesBot (1.029 test)
│   ├── dataset_builder.py        # Sinh & phân tầng tập SmartHome-FusedVN
│   ├── device_env.py             # Môi trường giả lập trạng thái Nhà thông minh
│   ├── mode_classifier.py        # Huấn luyện & đối sánh 5 mô hình phân loại chế độ
│   ├── inter_mode_dst.py         # Theo dõi trạng thái liên chế độ & đồng tham chiếu
│   ├── response_generator.py     # Bộ sinh hội thoại chống lặp + Transition Bridge + Guardrail
│   ├── dialogue_agent.py         # Tác nhân hội thoại đầu-cuối SmartHomeFusedAgent
│   ├── evaluate.py               # Đánh giá Ablation DST, BLEU/DIST, ảo giác & độ trễ
│   ├── visualize_results.py      # Vẽ toàn bộ biểu đồ phân tích
│   ├── run_all.py                # Pipeline chạy toàn bộ thực nghiệm SmartHome-FusedVN
│   ├── app.py                    # Giao diện web khung chat tối giản (Gradio)
│   └── api_server.py             # Backend FastAPI phục vụ ứng dụng Smart Home
├── tests/
│   └── test_system.py            # Bộ 7 kiểm thử đơn vị và tích hợp
├── requirements.txt
└── .gitignore
```

## Cài đặt & Chạy thử nghiệm

### 1. Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### 2. Chạy giao diện khung chat (Web UI)
```bash
python src/app.py
```
Mở trình duyệt tại `http://127.0.0.1:7860`.

### 3. Chạy Backend REST API cho ứng dụng Nhà thông minh
```bash
uvicorn src.api_server:app --host 127.0.0.1 --port 8000
```

### 4. Chạy lại toàn bộ thực nghiệm & kiểm thử
```bash
# Chạy thực nghiệm SmartHome-FusedVN & xuất biểu đồ
python src/run_all.py

# Tải dữ liệu gốc FusedChat & SalesBot và chạy benchmark quốc tế
python src/setup_external_data.py
python src/external_benchmarks.py

# Chạy toàn bộ unit & integration tests
python -m unittest discover -s tests -v
```

## Tóm tắt kết quả thực nghiệm

| Bộ dữ liệu | Bài toán | Kết quả nổi bật |
|---|---|---|
| **FusedChat** (`1.000` test / `19.298` lượt) | Phân loại chế độ (`ODD`/`TOD`/`TRANSITION`) | `Proposed Hybrid Context Router`: **99,01%** Acc, **97,90%** Macro-F1, lớp `TRANSITION` **95,83%** F1 (`+15,96%` so với Turn-Only) |
| **SalesBot** (`1.029` test / `18.238` lượt) | Pha chuyển tiếp & Ý định ẩn | `Context-Aware LinearSVC`: **99,66%** Acc, lớp `TRANSITION_BRIDGE` **97,10%** F1 (`+28,98%`); Dự đoán 6 ý định ẩn **96,60%** Acc; Ranking `Recall@1` **40,91%** (`MRR = 0,5677`) |
| **SmartHome-FusedVN** (`420` phiên) | Inter-Mode DST & Guardrail | **JGA: 53,66% → 90,24%** (`+36,58%`); **CRR: 24,00% → 97,33%** (`+73,33%`); **Ảo giác thông số: 17,07% → 2,44%**; Độ trễ **`3,757 ms/lượt`** |
