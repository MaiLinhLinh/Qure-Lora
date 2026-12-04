# Qure_option2 — Chữ chọn và sửa token ảnh liên quan

Cài đặt **Option 2** trong `../kien truc.docx` (mục 4.2, ý tưởng từ MELT, arXiv:2603.29291) cho bài toán Composed Image Retrieval trên FashionIQ. Thư mục này **độc lập**: không import code nào bên ngoài, không sửa thư mục khác.

## Kiến trúc

```
ảnh tham chiếu → Q-Former (dùng chung) → R [32×768] ┐
câu sửa        → Q-Former (chế độ chữ)  → T [L×768] ┤
                                                    ▼
   1. Điểm liên quan  sᵢ = mean_j (W_q Tⱼ)·(W_k Rᵢ)/√d
   2. Top-k           gᵢ = σ(sᵢ)·[i ∈ top-k]
   3. Sửa token       cᵢ = CrossAttn(Rᵢ → T),  Δᵢ = MLP([Rᵢ ; cᵢ]),  R'ᵢ = Rᵢ + gᵢ·Δᵢ
   4. Q-Former đọc lại  G = Q-Former(query_tokens, memory = LN(W_m·[R' ; T]))
   5. Vector truy vấn  q = norm(text_proj(mean(G)))                       [256]
ảnh đích → Q-Former → vision_proj → mean 32 token → norm → z              [256]
Loss: InfoNCE(q, z) trong batch — KHÔNG có nhánh negative, không mining hard negative
```

- Ba nhánh dùng **chung một Q-Former và chung `query_tokens`** như QuRe.
- Ảnh đích khác trong cùng batch là negative ngầm; ảnh đích trùng tên trong batch được coi là positive.
- Lớp cuối của MLP sinh Δ khởi tạo bằng 0 → lúc bắt đầu R' = R.
- Token không nằm trong top-k được giữ **y nguyên** (đã kiểm tra bằng test).

## Cấu trúc thư mục

| File | Nội dung |
|---|---|
| `model.py` | Nạp BLIP-2/QuRe (`build_backbone`), module `Option2Fusion`, mô hình `Option2Model` (encode R, T, z, loss) |
| `fiq_data.py` | FashionIQ chỉ positive: (ảnh tham chiếu, ảnh đích, câu, tên ảnh đích); ghép câu đúng như QuRe |
| `engine.py` | Config, dựng mô hình, đánh giá theo giao thức QuRe, lưu/nạp checkpoint |
| `train.py` | Huấn luyện + đánh giá mỗi epoch |
| `evaluate.py` | Đánh giá một checkpoint |
| `configs/option2.json` | Cấu hình chính (chạy trên GPU) |
| `configs/smoke_cpu.json` | Chạy thử vài bước trên CPU với dữ liệu trong máy |
| `third_party/lavis`, `third_party/data/utils.py` | **Chép nguyên vẹn** từ repo QuRe chính thức (`jaehyun-kwak/QuRe`, commit `6a50a27`) |

Hai chỗ code dùng `third_party` mà không sửa file:
1. Không chạy `lavis/models/__init__.py` và `lavis/processors/__init__.py` (hai file này nạp mọi mô hình LAVIS, cần thêm torchaudio…); chỉ nạp các file BLIP-2 cần dùng.
2. Khi dựng ViT, hàm tải `clip_vit_L.pth` từ URL được trỏ tạm sang file trong máy; checkpoint BLIP-2 được nạp bằng `load_from_pretrained` giống `from_config` của QuRe.

## Cần chuẩn bị

- Dữ liệu FashionIQ: `images/`, `captions/cap.{dress,shirt,toptee}.{train,val}.json`, `image_splits/split.{...}.val.json`.
- `blip2_pretrained_vitL.pth` và `clip_vit_L.pth` (trong máy đang có ở `Chay_Thu_Lora/Code-ablation/checkpoints/`).
- Thư mục cache Hugging Face có `bert-base-uncased` (`--hf-cache`, ví dụ `Code-ablation/checkpoints/hf_cache`); nếu bỏ trống thì transformers tự tải.
- Môi trường Python: dùng môi trường của QuRe (`third_party/environment_qure.yml`). Đã chạy thử với env `VAIC` (Python 3.13, torch 2.13 CPU, transformers 4.48).

## Chạy

Huấn luyện trên GPU:

```bash
python train.py --config configs/option2.json --fashioniq-root /path/to/fashionIQ --blip2-checkpoint /path/to/blip2_pretrained_vitL.pth --clip-checkpoint /path/to/clip_vit_L.pth --hf-cache /path/to/hf_cache --output-dir runs/option2
```

Tiếp tục từ checkpoint: thêm `--resume runs/option2/last.pt`.

Đánh giá:

```bash
python evaluate.py --checkpoint runs/option2/best.pt
```

Chạy thử trên CPU (3 bước, 16 mẫu, 4 truy vấn mỗi loại):

```bash
python train.py --config configs/smoke_cpu.json --device cpu
```

## Cấu hình chính (`configs/option2.json`)

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `epochs`, `batch_size` | 30, 16 | Như baseline QuRe/Code_KT; batch lớn hơn có nhiều negative ngầm hơn |
| `init_lr`, `min_lr` | 5e-6, 5e-8 | Q-Former, `query_tokens`, `ln_vision`, `text_proj`, `vision_proj`, `temp` (cosine theo epoch như QuRe) |
| `fusion_lr` | 1e-4 | Module Option 2 (khởi tạo mới), cùng lịch cosine |
| `topk` | 8 | Số token ảnh được sửa |
| `summary` | `qformer` | `mean` = ablation bỏ bước Q-Former đọc lại (q = mean(text_proj(R'))) |
| `rare_boost` | `false` | Bật phần sửa mẫu hiếm của MELT (công thức 6–9) |
| `rare_gamma`, `rare_eta`, `rare_momentum`, `rare_warmup_steps` | 2.2, 0.8, 0.99, 500 | Ngưỡng, cường độ (học được), EMA, số bước chờ trước khi gắn nhãn "hiếm" |

ViT luôn đóng băng; Q-Former được fine-tune toàn bộ như QuRe.

## Số tham số (đo khi chạy thử)

| Phần | Số tham số |
|---|---:|
| Backbone học được (giống QuRe) | 183.165.758 |
| Module Option 2 | 5.316.609 |
| Tổng học được | 188.482.367 |

## Kết quả ghi lại (`output_dir`)

- `history.json`: mỗi epoch có loss, lr, nhiệt độ, R@10/R@50 từng loại và trung bình, cùng các chỉ số phân tích: `gate_selected_mean` (trung bình gᵢ của token được chọn), `edit_ratio` (‖gᵢΔᵢ‖ / ‖Rᵢ‖), `selected_token_entropy` và `most_selected_tokens` (token nào hay được chọn), `rare_fraction` (nếu bật `rare_boost`).
- `best.pt` (chỉ trọng số học được, khoảng 0,75 GB), `last.pt` (thêm trạng thái optimizer để resume, khoảng 2,3 GB), `config.json`, `run_summary.json`.

## So với MELT gốc

| | MELT | Ở đây |
|---|---|---|
| Chọn token | Decoder chữ → ảnh, top-k | Điểm Q·K trung bình theo token chữ, top-k |
| Sửa token | Chỉ mẫu hiếm: cộng δ = η·r | Mọi mẫu: Δᵢ học được từ ngữ cảnh chữ riêng; phần mẫu hiếm là tùy chọn |
| Trộn | Q-Former(F̂'_r, F̂_m) | Q-Former đọc `[R' ; T]` làm encoder memory |
| Khử nhiễu điểm (DSD) | Có | Không (loss tính trực tiếp giữa q và z) |

Phần `rare_boost` theo công thức 6–9 của MELT, có hai điều chỉnh: phía chữ được lấy trung bình thành một vector (công thức 7 của bài trừ ma trận Q×D cho vector D chiều), và có `rare_warmup_steps` vì hiệp phương sai 768×768 ước lượng từ vài batch đầu gần như suy biến.

## Lưu ý

- Lớp chiếu `W_m` (768 → 1024) khởi tạo ngẫu nhiên, nên đầu ra của bước Q-Former đọc lại lúc đầu chưa có nghĩa. Nếu loss giảm chậm, so với `summary: "mean"` để xem bước này có cần không.
- AMP (fp16) chỉ bật trên GPU; bản chạy thử CPU dùng fp32 và chưa kiểm tra được đường AMP.
- Chưa chạy huấn luyện đầy đủ; kết quả chạy thử chỉ xác nhận code chạy thông và gradient đi đúng.
