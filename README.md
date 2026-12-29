# Benchmark Thực Nghiệm 2 Tầng: CGA, Island-CGA, Standard QIGA, General HQGA và API-QIGA

Mã nguồn nghiên cứu Python sạch, chuẩn mô-đun và có khả năng tái lập hoàn toàn, triển khai **khung thực nghiệm 2 tầng (Two-Tier Empirical Benchmark)** để so sánh các thuật toán di truyền cổ điển, lấy cảm hứng lượng tử (quantum-inspired) và lai lượng tử cổng logic (gate-based hybrid quantum), bao gồm thuật toán đề xuất **API-QIGA (Adaptive Phase-Interference Quantum-Inspired Genetic Algorithm)**.

---

## 1. Cấu trúc thư mục dự án

```text
QGA-vs-QIGA-vs-GA/
├── README.md                  # Tài liệu hướng dẫn sử dụng (tiếng Việt)
├── requirements.txt           # Danh sách thư viện Python & Qiskit >= 1.2
├── pyproject.toml             # Cấu hình pytest (pythonpath)
├── configs/
│   ├── smoke_test.yaml        # Kiểm thử nhanh đầu-cuối (2 seeds, 15 thế hệ + ablation nhỏ)
│   ├── tier1_nisq.yaml        # Tầng 1 - So sánh trực tiếp quy mô NISQ (30 seeds, 6-14 biến/qubit)
│   └── tier2_scaling.yaml     # Tầng 2 - Kiểm chứng khả năng mở rộng (30 seeds, 30-100 biến)
├── src/
│   ├── __init__.py
│   ├── problems/
│   │   ├── base.py            # Lớp cơ sở BaseProblem: đếm NFE nghiêm ngặt & theo dõi nghiệm tốt nhất
│   │   ├── continuous.py      # Hàm liên tục: Sphere, Rastrigin, Salomon
│   │   ├── knapsack.py        # 0-1 Knapsack (sinh dữ liệu tương quan mạnh, DP chính xác, toán tử sửa tham lam)
│   │   └── tsp.py             # TSP mã hóa Random-Key, Held-Karp DP, bộ đọc TSPLIB, tùy chọn 2-opt
│   ├── algorithms/
│   │   ├── base.py            # BaseOptimizer, OptimizationResult, đo thời gian/RAM, phép đo lượng tử dùng chung
│   │   ├── cga.py             # Classical GA (CGA) & Island-Model CGA (mô hình đảo di cư vòng)
│   │   ├── qiga.py            # Standard QIGA chuẩn Han & Kim (1 quần thể)
│   │   ├── hqga_qiskit.py     # General HQGA chạy mạch lượng tử thật trên Qiskit Aer (Ideal & Noisy)
│   │   └── api_qiga.py        # Thuật toán đề xuất API-QIGA (có đầy đủ cờ bật/tắt ablation)
│   ├── experiments/
│   │   ├── runner.py          # Bộ chạy thực nghiệm thống nhất (checkpoint/resume, đa tiến trình, lưu log)
│   │   ├── run_tier1.py       # Script CLI chạy Tầng 1 (5 thuật toán)
│   │   ├── run_tier2.py       # Script CLI chạy Tầng 2 (4 thuật toán)
│   │   └── run_ablation.py    # Script CLI chạy nghiên cứu loại bỏ thành phần (Ablation Study)
│   └── analysis/
│       ├── stats.py           # Thống kê Mean±Std, Median(IQR), kiểm định Wilcoxon rank-sum, xuất CSV/LaTeX
│       └── plots.py           # Vẽ biểu đồ 300 DPI (PNG + PDF): Hội tụ, Double Advantage, Scaling, Ablation
├── data/
│   └── tsplib/                # Chứa các file .tsp chuẩn của TSPLIB hoặc file fallback có gắn nhãn rõ
├── results/                   # Thư mục lưu kết quả thực nghiệm (CSV, JSON, bảng LaTeX, hình PNG/PDF)
└── tests/
    ├── test_problems.py       # Kiểm thử các bài toán, DP chính xác, giới hạn NFE
    ├── test_algorithms.py     # Kiểm thử 5 thuật toán, tái lập seed, Qiskit không cảnh báo cũ, cờ ablation
    └── test_fairness.py       # Khẳng định Equal-NFE nghiêm ngặt & 100% nghiệm hợp lệ trên mọi thuật toán
```

---

## 2. Yêu cầu hệ thống & Cài đặt

- **Python:** 3.10 trở lên (đã kiểm thử ổn định trên Python 3.12).
- **Qiskit hiện đại:** `qiskit >= 1.2` và `qiskit-aer` (tuyệt đối không sử dụng các API cũ đã lỗi thời từ Qiskit 0.x như `BasicAer`, `qiskit.execute`, `opflow`).

Cài đặt toàn bộ thư viện:

```bash
pip install -r requirements.txt
```

---

## 3. Bộ bài toán & Cơ chế công bằng (Equal-NFE)

Mọi bài toán đều kế thừa `BaseProblem`, chuẩn hóa về **bài toán tối tiểu hóa (minimization)** và áp dụng quy ước mã hóa thống nhất **1 biến = 1 qubit**:

- **Hàm liên tục (`Sphere`, `Rastrigin`, `Salomon`):** Giải mã trực tiếp xác suất qubit $p_j = P(|1\rangle_j) \in [0, 1]$ sang miền thực $x_j = l_j + (u_j - l_j) \cdot p_j$.
- **0-1 Knapsack:** Sinh dữ liệu tương quan mạnh (strongly-correlated) cố định theo `instance_seed`, tính nghiệm tối ưu chính xác bằng quy hoạch động (DP) và dùng chung một toán tử sửa tham lam (loại vật có $v_j/w_j$ thấp nhất khi quá tải, sau đó thêm vật có $v_j/w_j$ cao nhất còn vừa sức chứa).
- **TSP (Bài toán người du lịch):** Dùng mã hóa **Random-Key** ($k \in [0, 1]^n \implies \text{tour} = \text{argsort}(k)$), đảm bảo 100% chu trình Hamilton hợp lệ chỉ với $n$ qubit thay vì $n^2$.
  - Tầng 1 ($n \in \{8, 10, 12\}$): Tính nghiệm tối ưu chính xác bằng thuật toán Held-Karp DP.
  - Tầng 2 (`eil51`, `berlin52`, `st70`): Hỗ trợ đọc file `.tsp` chuẩn `EUC_2D` và tùy chọn tinh chỉnh `2-opt` đồng nhất (mặc định tắt `use_2opt_budget: 0`).
- **Kiểm soát ngân sách NFE nghiêm ngặt:** Mỗi lần đánh giá nghiệm làm tăng biến đếm `problem.nfe`; vượt quá `max_nfe = pop_size * max_generations` sẽ báo lỗi ngay lập tức. Toàn bộ 5 thuật toán tiêu thụ chính xác cùng một số lượng NFE ở mọi thế hệ.

---

## 4. Các thuật toán được cài đặt

1. **`CGA` (`ClassicalGA`):** Thuật toán di truyền cổ điển đơn quần thể (chọn lọc giải đấu $k=3$, lai ghép BLX-$\alpha$ / uniform, đột biến Gaussian / bit-flip, giữ tinh hoa elitism).
2. **`IslandCGA`:** Thuật toán di truyền cổ điển mô hình đảo ($U$ đảo, mỗi đảo $M$ cá thể, di cư vòng mỗi 5 thế hệ) — đối chứng công bằng cho cấu trúc đa vũ trụ của `API-QIGA`.
3. **`StandardQIGA`:** Thuật toán di truyền lấy cảm hứng lượng tử chuẩn Han & Kim (1 quần thể, góc quay cố định $\Delta\theta = 0.01\pi$).
4. **`GeneralHQGA` (`ideal` và `noisy`):** Thuật toán di truyền lai lượng tử chạy mạch cổng thật (`H`, `R_y`, lớp vướng víu vòng `CNOT` nông) trên `AerSimulator`:
   - `ideal`: mô phỏng `statevector` chính xác.
   - `noisy`: mô phỏng mô hình nhiễu NISQ (depolarizing 1-qubit $10^{-3}$, 2-qubit `CX` $10^{-2}$, lỗi đọc $1.5 \times 10^{-2}$, có tùy chọn `thermal_relaxation_error`).
5. **`APIQIGA` (Đề xuất):** Cấu trúc đa vũ trụ với 4 cơ chế chính (đều có cờ bật/tắt để chạy ablation):
   - Bước quay suy giảm động $\Delta\theta^{(t)}$ theo lũy thừa $\gamma$.
   - Giao thoa pha lượng giác thích nghi theo entropy Shannon $H_u^{(t)}$ của từng vũ trụ.
   - Chọn vũ trụ đối tác theo tổng hạng chất lượng (fitness rank) và khoảng cách pha (phase distance rank).
   - Cơ chế giải kết hợp chống trì trệ (anti-stagnation decoherence reset) có kiểm soát.

---

## 5. Hướng dẫn kiểm thử & Chạy thực nghiệm

### Bước 1: Chạy toàn bộ unit test & kiểm thử công bằng

```bash
pytest -v
```

### Bước 2: Chạy Smoke Test đầu-cuối (sinh đủ bảng & 4 loại biểu đồ)

```bash
python -m src.experiments.run_tier1 --config configs/smoke_test.yaml
```

Kết quả được lưu tại `results/smoke_test/`.

### Bước 3: Chạy Benchmark Tầng 1 (Quy mô NISQ, 30 seeds, 5 thuật toán)

```bash
python -m src.experiments.run_tier1 --config configs/tier1_nisq.yaml --n-jobs 4
```

> **Lưu ý kiểm soát thời gian chạy `GeneralHQGA` ở $n = 14$ qubit:** Nên theo dõi thời gian chạy 1 seed ở $n = 14$ trên CPU của bạn trước khi chạy toàn bộ 30 seeds. Nếu quá chậm, bạn chỉ cần chỉnh lại `configs/tier1_nisq.yaml` (ví dụ giảm xuống `d in {6, 8, 10, 12}` hoặc giảm `max_generations` xuống `80`) mà không cần sửa mã nguồn lõi. Bộ chạy hỗ trợ **checkpoint tự động theo từng lượt chạy** — nếu bị ngắt giữa chừng, chạy lại đúng lệnh trên sẽ tự động chạy tiếp từ chỗ dừng.

### Bước 4: Chạy Benchmark Tầng 2 (Quy mô lớn, 30 seeds, 4 thuật toán)

```bash
python -m src.experiments.run_tier2 --config configs/tier2_scaling.yaml --n-jobs 4
```

> **Lưu ý về dữ liệu TSPLIB (`eil51`, `berlin52`, `st70`):** Hãy đặt các file `.tsp` chuẩn từ kho TSPLIB vào thư mục `data/tsplib/` (`eil51.tsp`, `berlin52.tsp`, `st70.tsp`) để dùng đúng tọa độ chuẩn và nghiệm tối ưu công bố (`426`, `7542`, `675`). Nếu máy không có sẵn file và chạy offline, hệ thống sẽ tự sinh file tọa độ cố định theo seed có ghi rõ nhãn `SYNTHETIC_FALLBACK` trong file `.tsp`, đồng thời ghi nhận `problem_source: "synthetic_fallback"` (và `known_optimum: null`) vào màn hình log và `metadata.json` để đảm bảo minh bạch tuyệt đối khi viết bài báo.

### Bước 5: Chạy Nghiên cứu Ablation (5 biến thể API-QIGA, 30 seeds)

```bash
python -m src.experiments.run_ablation --n-jobs 4
```

Các cờ dòng lệnh hỗ trợ chung cho các script thực nghiệm:
- `--config <đường_dẫn_yaml>`: chọn file cấu hình tùy chỉnh.
- `--n-jobs <số_luồng>`: chạy song song nhiều tiến trình trên CPU.
- `--output-dir <thư_mục>`: đổi nơi lưu kết quả.
- `--no-resume`: chạy lại từ đầu, bỏ qua checkpoint cũ.
- `--no-analysis`: chỉ chạy tối ưu hóa, chưa sinh bảng và biểu đồ.

---

## 6. Kết quả đầu ra tự động

Mỗi đợt thực nghiệm sẽ xuất đầy đủ vào thư mục `output_dir`:
- **Dữ liệu thô & nhật ký:** `runs.csv`, `histories.json`, `metadata.json`, và thư mục `checkpoints/`.
- **Bảng thống kê & kiểm định:** `summary_stats.csv`, `wilcoxon_tests.csv`, và bảng LaTeX chuẩn `booktabs` (`summary_table.tex`) kèm ký hiệu thắng/hòa/thua (`+ / = / -`) ở mức ý nghĩa $\alpha = 0.05$.
- **4 nhóm biểu đồ chất lượng công bố (300 DPI, cả PNG và PDF):**
  1. `convergence_curves.{png,pdf}` (và từng bài toán riêng `convergence_<problem>.{png,pdf}`): đường hội tụ trung bình $\pm 95\%$ CI theo NFE.
  2. `double_advantage.{png,pdf}`: biểu đồ Double Advantage (gốc tọa độ tại `CGA (0%, 0%)`, elip tin cậy $1\sigma / 2\sigma$ sau khi lọc ngoại lai bằng Z-score trung vị, khung phóng to Góc phần tư I, và boxplot toàn bộ dữ liệu gốc).
  3. `scaling_curve.{png,pdf}`: đồ thị thang log thời gian chạy và đỉnh RAM theo số chiều / số qubit $n$.
  4. `ablation_comparison.{png,pdf}`: so sánh phân bố và giá trị trung bình của 5 biến thể `API-QIGA`.
