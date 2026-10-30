Giữ nguyên backbone QuRe:
- image encoder
- một Q-Former duy nhất, shared toàn bộ
- một self.query_tokens duy nhất, shared toàn bộ
- text_proj và vision_proj: 768 → 256
- L2-normalize
- retrieval score: query vector × 32 target tokens, lấy max
- cách encode/gallery và evaluation FashionIQ

Chỉ thay đổi:
1. Bỏ nhánh negative image.
2. Bỏ random-negative, rerank, hard-negative sampling.
3. Thay input/luồng đi qua Q-Former của Exp1, Exp2, Exp3.
4. Thay loss vì loss gốc bắt buộc cần target và negative.

## Baseline giữ nguyên từ QuRe

Mọi thành phần không liên quan trực tiếp đến negative branch, hard-negative sampling hoặc các luồng fusion mới phải giữ đúng baseline FashionIQ của QuRe. Điều này giúp khác biệt kết quả giữa Exp1, Exp2 và Exp3 chỉ đến từ kiến trúc/loss được đề xuất.

```text
Backbone và pretrained initialization
- model/backbone: BLIP-2 pretrain_vitL.
- checkpoint: BLIP-2 pretrained ViT-L của QuRe.
- vision encoder: clip_L, image size 224, freeze_vit=True, vit_precision=fp16.
- Q-Former: một instance shared; 32 query tokens; hidden size 768;
  cross-attention frequency và pretrained Q-Former weights giữ như QuRe.
- retrieval heads: text_proj và vision_proj, 768 → 256.
- max text length: 32.

Training FashionIQ
- epochs: 30.
- optimizer: AdamW.
- batch size: 32.
- init_lr: 5e-6.
- cosine LR schedule: 5e-6 → 5e-8.
- weight_decay: 5e-2.
- random_seed: 1000.
- image preprocessing: 224 × 224, target padding ratio 1.25.
- mixed precision: fp16.
```

Các config chỉ phục vụ QuRe negative/hard-negative phải tắt hoặc bỏ, vì kiến trúc mới không có negative branch:

```text
negative_definition_epoch_num
negative
use_rerank
rerank_warmup
consecutive_threshold
percentage_threshold
init_topk
```

`self.temp` và config `use_temp` của QuRe được giữ trong checkpoint/model nếu cần tương thích weight, nhưng không dùng score-temperature pathway của QuRe khi train KL feature-alignment: pathway đó chỉ áp dụng cho cặp score `[score_target, score_negative]` đã bị loại bỏ.

Các tham số mới chỉ được thêm khi kiến trúc/loss yêu cầu:

```text
- Exp2: reference_memory_proj (768 → D_visual).
- Exp3: hỗ trợ text-only Q-Former và inputs_embeds cho T.
- Loss mới: loss_kl; tùy ablation có lambda_var, gamma và epsilon cho variance regularization.
```

Chỉ có một image encoder, một Q-Former, và một parameter query_tokens, dùng chung tuyệt đối giữa mọi nhánh và mọi stage, đúng kiểu QuRe.
Không có negative-image branch, không hard-negative sampling.
Target vẫn là ảnh nhãn đúng của triplet FashionIQ, dùng để tạo feature đích khi train.

Exp1
(ref image, text, shared query tokens)
  → shared Q-Former → reference_text feature

(target image, shared query tokens)
  → shared Q-Former → target feature


Exp2
(ref image, shared query tokens)
  → shared Q-Former → reference feature

(reference feature, text, shared query tokens)
  → shared Q-Former → reference_text feature

(target image, shared query tokens)
  → shared Q-Former → target feature

### Chi tiết Exp2: reference feature là `encoder_hidden_states`

Exp2 gọi cùng một shared Q-Former hai lần cho nhánh query. Không tạo Q-Former hoặc query-token parameter mới.

```text
Stage 1 - mã hóa reference image
reference image
  → image encoder
  → visual patch tokens V_ref: [B, N_visual, D_visual]
  → shared Q-Former + self.query_tokens
  → R: [B, 32, 768]
```

`R` là 32 query-token outputs của stage 1, lấy trước `vision_proj` và trước pooling. Nó là `reference feature` dùng cho stage fusion.

Q-Former của QuRe được cấu hình để nhận `encoder_hidden_states` có chiều `D_visual`, trong khi `R` có hidden size 768. Vì vậy, thêm một adapter học được chỉ để đổi chiều tensor:

```text
M_ref = reference_memory_proj(R)
reference_memory_proj: 768 → D_visual
M_ref: [B, 32, D_visual]
```

Adapter này không phải Q-Former mới và không thay đổi shared Q-Former/query tokens.

```text
Stage 2 - fusion reference feature + text
text tokens + self.query_tokens
  → self-attention trong chính shared Q-Former

self.query_tokens đã nhận text context
  → cross-attention tới M_ref (= encoder_hidden_states)
  → reference_text hidden: [B, 32, 768]
  → text_proj, mean-pool, L2-normalize
  → q: [B, 256]
```

Nhánh target không đổi:

```text
target image
  → image encoder
  → cùng shared Q-Former + self.query_tokens
  → target hidden: [B, 32, 768]
  → vision_proj, L2-normalize
  → target tokens: [B, 32, 256]
```

Exp3
(text, shared query tokens)
  → shared Q-Former → text feature

(text feature, ref image, shared query tokens)
  → shared Q-Former → reference_text feature

(target image, shared query tokens)
  → shared Q-Former → target feature

### Chi tiết Exp3: text feature là text-like tokens trong self-attention

Exp3 cũng dùng duy nhất shared Q-Former và duy nhất parameter `self.query_tokens`. Stage 2 không đưa raw text vào lần thứ hai; nó chỉ dùng text feature `T` tạo ở Stage 1.

```text
Stage 1 - mã hóa raw text
[text token IDs, self.query_tokens]
  → self-attention trong shared Q-Former
  → cross-attention được skip vì không có encoder memory
  → lấy 32 query-token outputs đầu
  → T: [B, 32, 768]
```

`T` là text feature gồm 32 latent tokens, không phải vocabulary token IDs. Vì vậy, trong Stage 2 nó đóng vai text-like token embeddings, thay cho raw text tokens của Exp1.

```text
Stage 2 - fusion text feature + reference image
[self.query_tokens, T]
  → self-attention trong cùng shared Q-Former
  → output self-attention: [B, 64, 768]

32 query-token positions đầu đã nhận thông tin từ T
  → cross-attention với V_ref của reference image
  → reference_text hidden: [B, 32, 768]
  → text_proj, mean-pool, L2-normalize
  → q: [B, 256]
```

Trong Stage 2, `self.query_tokens` vẫn là đúng parameter `self.query_tokens.expand(B, -1, -1)` của QuRe. Không tạo query tokens mới, không khởi tạo lại, và không dùng output query tokens của Stage 1 để thay thế parameter này.

Vai trò các tokens trong Stage 2:

```text
- 32 query-token positions đầu: self-attend với T, rồi cross-attend V_ref.
- 32 T-token positions sau: chỉ tham gia self-attention, giống vai trò text tokens trong Exp1.
- V_ref: chỉ là encoder_hidden_states của cross-attention, không được ghép với T.
```

Để hỗ trợ Exp3, Q-Former cần hai mở rộng interface tối thiểu:

```text
1. Text-only Stage 1: nếu encoder_hidden_states=None, cross-attention layers được skip thay vì assert lỗi.
2. Fusion Stage 2: hỗ trợ inputs_embeds=T [B, 32, 768] bên cạnh query_embeds,
   vì T là latent vectors chứ không phải input_ids do tokenizer tạo ra.
```

Conceptual call cho Stage 2:

```python
fusion_output = self.Qformer.bert(
    inputs_embeds=T,              # text-like tokens [B, 32, 768]
    query_embeds=self.query_tokens.expand(B, -1, -1),
    attention_mask=query_plus_T_mask,
    encoder_hidden_states=V_ref,  # chỉ reference-image visual tokens
    encoder_attention_mask=V_ref_mask,
    return_dict=True,
)
reference_text_hidden = fusion_output.last_hidden_state[:, :32, :]
```


Lưu ý chỉ là “dùng chung parameter”, không phải lấy output query tokens của stage trước thay thế parameter self.query_tokens. Mỗi lần gọi Q-Former vẫn dùng cùng self.query_tokens.expand(B, -1, -1) của QuRe.

## In-batch contrastive loss (loss hiện tại)

Ba Exp giữ nguyên toàn bộ kiến trúc Q-Former mô tả ở trên. Chỉ objective
training được đổi từ feature-KL sang in-batch contrastive loss. Không tạo
negative-image branch, không random-negative, không hard-negative mining và
không rerank.

Với batch B, reference-text branch tạo B query vectors đã L2-normalize:

```text
q_i: [256], i = 1..B
```

Target branch tạo B ảnh target; mỗi ảnh có 32 token đã L2-normalize:

```text
T_j = [t_j,1, ..., t_j,32], t_j,k: [256], j = 1..B
```

Score training giữ chính xác rule retrieval của QuRe:

```text
S_i,j = max_k(q_i dot t_j,k)
```

`S` có shape `[B, B]`. Hàng `i` là score của query `i` với tất cả target
images trong batch. Cột/target cùng index `j=i` là positive của query đó; các
target image của sample khác (`j != i`) là in-batch implicit negatives. Chúng
không phải ảnh negative được lấy/sinh thêm từ dataset.

Loss là cross-entropy/InfoNCE trên các score QuRe đã temperature-scale bằng
chính `self.temp` của QuRe (khởi tạo 0.07):

```text
L_contrastive = mean_i CE(S_i,: / self.temp, label=i)
```

Nếu hai sample trong batch có cùng exact FashionIQ target image, cả hai cột
target đó được xem là positives cho nhau trong code, tránh false negative.

Vì score của loss là đúng scalar score được inference dùng để rank gallery
images, objective trực tiếp ép:

```text
S_i,i > S_i,j for all j != i
```

Inference không đổi:

```text
S_i,gallery_image = max_k(q_i dot t_gallery,k)
sort gallery images by S_i,gallery_image descending
```

Config hiện tại dùng `batch_size=16` để mỗi query có tối đa 15 target images
khác làm in-batch competitors. `eval_batch_size=8` và `num_workers=4` được giữ
để peak memory inference an toàn như các run Code-ablation trước. Contrastive
loss tự chống global feature collapse qua các competitors trong batch, nên
baseline hiện tại đặt `use_variance=false`. Có thể báo cáo ablation riêng
`contrastive + variance` sau khi contrastive-only chạy ổn định.

## KL loss (phương án cũ, không dùng trong config hiện tại)

### KL loss của QuRe gốc

QuRe gốc không tính KL trực tiếp giữa feature query và feature target. Với mỗi query, model tạo hai scalar retrieval scores:

```text
score_target   = max_k(query_feature · target_token_k)
score_negative = max_k(query_feature · negative_token_k)
```

Sau đó QuRe đưa hai score qua softmax và ép target thắng negative:

```text
logits = [score_target, score_negative]
label  = [1, 0]
loss   = KL(log_softmax(logits), label)
```

Khi bỏ nhánh negative, không thể dùng nguyên loss này: chỉ còn một scalar `score_target`, nên `softmax([score_target]) = [1]` và loss luôn bằng 0.

### KL feature-alignment cho Exp1, Exp2 và Exp3

Ba exp có cách tạo `reference_text` khác nhau, nhưng dùng chung cùng một objective dưới đây. Q-Former, query tokens, `text_proj`, `vision_proj`, chuẩn hóa L2 và retrieval rule vẫn giữ như QuRe.

```text
Reference-text branch (output của Exp1 / Exp2 / Exp3)
  Q-Former output: [B, 32, 768]
  → text_proj: 768 → 256
  → query tokens: [B, 32, 256]
  → mean trên 32 tokens
  → L2-normalize
  → q: [B, 256]

Target branch
  Q-Former output: [B, 32, 768]
  → vision_proj: 768 → 256
  → L2-normalize
  → T: [B, 32, 256]
```

Giữ chính xác retrieval score của QuRe cho target:

```text
similarity_k = q · T_k, k = 1..32
k* = argmax_k(similarity_k)
t* = T_k*                         # [B, 256]
```

`t*` không phải toàn bộ target image; nó là query token của target có score lớn nhất với query hiện tại. Trong QuRe gốc, chính token này quyết định `score_target = max_k(q · T_k)`.

Để dùng KL divergence, chuyển hai embedding 256-D thành hai phân phối bằng softmax trên chiều feature:

$$
p_q = \operatorname{softmax}(q), \qquad
p_t = \operatorname{softmax}(t^*)
$$

Objective đề xuất:

$$
\mathcal{L}_{KL} = KL(p_t \parallel p_q)
$$

Code PyTorch:

```python
# query_tokens_256: [B, 32, 256], từ text_proj
q = F.normalize(query_tokens_256.mean(dim=1), dim=-1)  # [B, 256]

# target_tokens_256: [B, 32, 256], từ vision_proj
target_tokens = F.normalize(target_tokens_256, dim=-1)

similarities = torch.bmm(target_tokens, q.unsqueeze(-1)).squeeze(-1)
# similarities: [B, 32]

best_idx = similarities.argmax(dim=1)
target_best = target_tokens[
    torch.arange(q.size(0), device=q.device), best_idx
]  # [B, 256]

loss_kl = F.kl_div(
    F.log_softmax(q, dim=-1),
    F.softmax(target_best, dim=-1),
    reduction="batchmean",
)
```

`F.kl_div` nhận input thứ nhất là log-probability và input thứ hai là probability. Vì vậy đoạn code trên đúng với $KL(p_t \parallel p_q)$: target feature là phân phối đích, query feature học để khớp target feature.

### Retrieval khi evaluation/inference

Không thay đổi cơ chế của QuRe:

```text
q [256] × T_gallery [N_gallery, 32, 256]
  → dot product với từng gallery token
  → max trên 32 token của mỗi ảnh
  → sắp xếp score giảm dần và lấy Top-K
```

### Chống feature collapse (khuyến nghị ablation riêng)

`loss_kl` chỉ ép query của một sample gần target đúng của sample đó. Nếu chỉ dùng loss này, model có nghiệm suy biến: mọi query và mọi target đều output cùng một vector; KL vẫn thấp nhưng mọi gallery image có score gần bằng nhau.

Có thể chạy hai ablation:

```text
KL-only:
L_total = L_KL

KL + variance regularization:
L_total = L_KL + lambda_var × (L_var(q_pre_norm) + L_var(t*_pre_norm))
```

`L_var` không tạo negative image hay hard-negative. Nó đo standard deviation của từng chiều feature trên các sample trong batch và phạt khi feature thiếu đa dạng:

$$
\mathcal{L}_{var}(Z) = \frac{1}{D}
\sum_{d=1}^{D}
\max\left(0, \gamma - \sqrt{\operatorname{Var}(Z_{:,d}) + \epsilon}\right)
$$

Nên tính `L_var` trên feature 256-D trước L2-normalize. Đây là regularization mới, không phải loss của QuRe gốc; do đó cần báo cáo riêng kết quả `KL-only` và `KL + variance`.

## Exp5: Exp1 + text-only auxiliary contrastive loss

Exp5 giữ nguyên hoàn toàn nhánh retrieval chính của Exp1, sau đó thêm một
nhánh text-only. Mọi lần gọi đều dùng cùng một Q-Former, cùng parameter
`self.query_tokens`, cùng `text_proj`, `vision_proj`, và target branch.

```text
Exp1 main branch:
(reference image, raw text, shared query tokens)
  -> shared Q-Former with reference visual memory
  -> q_RT [B, 256]

Text-only auxiliary branch:
(raw text, same shared query tokens)
  -> same shared Q-Former, self-attention only; no image memory/cross-attention
  -> q_T [B, 256]

Target branch:
(target image, same shared query tokens)
  -> shared Q-Former
  -> T [B, 32, 256]
```

Hai score matrices đều giữ đúng retrieval score của QuRe:

```text
S_RT[i,j] = max_k(q_RT[i] dot T[j,k])
S_T[i,j]  = max_k(q_T[i] dot T[j,k])
```

Mỗi score matrix dùng in-batch multi-positive InfoNCE. Hai target có cùng
exact `target_name` là positives bổ sung; không target trùng nào bị xem là
negative. Objective được tối thiểu hóa là:

```text
L_total = L_contrastive(reference_text -> target)
        + lambda_text * L_contrastive(text -> target)
        + lambda_var * L_var
```

Config Exp5 đặt `lambda_text = 1.0` và `lambda_var = 0.0`. Dấu giữa hai
contrastive loss là `+`: tối ưu hóa cần giảm đồng thời cả main loss lẫn
auxiliary loss. Exp5 không đọc/sampling negative image và không reranking.
