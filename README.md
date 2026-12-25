# Llavon LoRA Trainer

`llavon-lora` 是以 TorchSharp 建置的獨立、跨平台 .NET 8 CLI 與函式庫，用完全由
呼叫端提供的數值 token ID 與位置層級遮罩，為 Hugging Face Llama checkpoint
微調 LoRA adapter。

trainer 不含斷詞器、詞彙、特殊 token ID、注音表、候選字表或任何語言特定資料。

預設的 loss 語意與既有的輸入法訓練程式碼一致：

- 位置 `p - 1` 的 logits 預測 `labels[p]`；
- `loss_weights[p] == 0` 會把位置 `p` 排除在 loss 之外；
- `candidate_masks[p]` 會把位置 `p` 的交叉熵限制在提供的 token ID；
- 目標不在其候選遮罩中時，會在 JSONL 驗證階段被拒絕；
- loss 是可訓練位置上的加權平均。

## 需求

- 開發需要 .NET 8 SDK；
- 自動發行版支援 CPU 與 macOS 的 Metal（MPS）GPU 訓練，不需要 CUDA 或
  NVIDIA 驅動程式；macOS 產物內含啟用 MPS 的 LibTorch，因此 `--device mps`
  不需要額外下載；
- Windows x64 的 CPU 發行版可用 `llavon-lora runtime install --backend cuda`
  另外下載 CUDA LibTorch（見〈GPU 執行階段〉），不需要 CUDA Toolkit，執行時需要
  相容的 NVIDIA 驅動程式；也可以用預先建置的 NuGet 二進位檔在本機發佈 CUDA 版本，
  建置時同樣不需要 CUDA Toolkit 或 NVCC；
- AMD GPU 使用 ROCm：LibTorch 沒有 Vulkan 訓練後端，而 PyTorch 讓 ROCm 走
  `cuda` 裝置名稱，因此 `--device cuda` 在 ROCm 版本上就是 AMD GPU。建置時會
  下載 PyTorch 官方的 ROCm LibTorch（壓縮檔約 4.9 GB，解開後約 9.4 GB），
  執行時需要支援的 AMD 顯示卡與驅動程式。

TorchSharp 與預先建置的 LibTorch 二進位檔會從 NuGet 還原。CLI 可以發佈成
self-contained，因此目標機器不需要 .NET 執行階段。Apple Silicon 建置會把
LibTorch 重新指向內附的 OpenMP 執行階段，因此 macOS 使用者不需要另外用
Homebrew 安裝 `libomp`。

## 輸入格式

訓練資料是 UTF-8 JSONL。每個非空行是一筆完整序列：

```json
{
  "tokens": [1, 120, 121, 3, 901, 902, 2],
  "labels": [-100, -100, -100, -100, 901, 902, 2],
  "loss_weights": [0, 0, 0, 0, 1, 1, 1],
  "attention_mask": [1, 1, 1, 1, 1, 1, 1],
  "candidate_masks": [null, null, null, null, [901, 950], [902, 977], null]
}
```

`input_ids` 是 `tokens` 的別名，`loss_mask` 是 `loss_weights` 的別名。省略
`labels` 時會等於 `tokens`；省略 `attention_mask` 時每個位置都會被關注。
`candidate_masks` 可在一般的全詞彙 causal loss 下省略。
若資料已包含候選遮罩，可在 `train` 或 `validate` 加上 `--no-candidate-loss`，
忽略整個 `candidate_masks` 欄位（包含候選遮罩驗證），不必重新產生 JSONL。

上述所有 ID 都是佔位符。產生 JSONL 的處理程序必須提供實際的 ID 與遮罩。

## 建置與測試

```sh
dotnet restore Llavon.Lora.slnx --configfile NuGet.Config
dotnet build Llavon.Lora.slnx -c Release --no-restore
dotnet test tests/Llavon.Lora.Tests/Llavon.Lora.Tests.csproj \
  -c Release --no-build --no-restore
```

一般測試套件只使用 CPU 後端，因此不需要 GPU 或 NVCC。CI 會在 macOS 15 上執行
Metal（MPS）冒煙測試，並建置 ROCm 後端確認可編譯。有 GPU 的機器可以手動執行
同樣的冒煙測試：

```sh
scripts/fetch-libtorch-rocm.sh
LLAVON_LORA_REQUIRE_CUDA=1 \
LLAVON_LORA_TORCH_LIB="$HOME/.cache/llavon-lora/libtorch-rocm7.0-2.10.0/libtorch/lib" \
  dotnet test tests/Llavon.Lora.Tests/Llavon.Lora.Tests.csproj -c Release \
  -p:TorchBackend=rocm-linux --filter FullyQualifiedName~CudaTrainingCompletesOneStep
```

## 驗證資料

```sh
dotnet run --project src/Llavon.Lora.Cli -c Release -- validate \
  --train-data local-typing-tokens.jsonl \
  --vocab-size 18546 \
  --max-seq-length 384
```

驗證只讀取數值 JSONL，不會載入模型。

## 輸入法整合測試

正式 CLI 刻意不對文字斷詞，也不載入輸入法表。它只接受完整的數值 token、
label、weight、attention 與候選遮罩陣列。`tests/Llavon.Lora.Integration`
執行檔內含 `ime-core` 相容的斷詞器，用來準備公開驗證 fixture，以及量測基礎模型
與訓練後的 adapter。這是僅供測試的程式碼，不會包含在 CLI 或 Core 組件中。

表檔案必須與模型 checkpoint 相符。目前公開的
`tony65535/llavon-ime-llama-250m` checkpoint 使用 commit `00e3042` 的
`ime-core` 表；更後面的表含有超出其詞彙的 token ID。

當模型、驗證資料與相符的表都在本機時，可直接執行僅供測試的 CUDA fixture：

```powershell
dotnet run --project tests/Llavon.Lora.Integration `
  -c Release -p:TorchBackend=cuda-windows -- `
  --model-config artifacts/integration/config.json `
  --model artifacts/integration/model.safetensors `
  --vocab-file artifacts/integration/ime_vocab.json `
  --tables-dir artifacts/integration/ime-core-00e3042/table `
  --validation-data artifacts/integration/validation.jsonl `
  --work-dir artifacts/integration/lora-run `
  --max-steps 42 --learning-rate 0.0001
```

這個 fixture 會直接在驗證資料列上訓練，因此其訓練後分數只驗證端到端 LoRA
流程，不是泛化指標。

## 訓練

基礎模型必須是未量化的 Hugging Face Llama checkpoint，放在單一
`model.safetensors` 檔中，或是包含該檔的目錄。支援以
`model.safetensors.index.json` 分片的模型。架構參數會從 `--model-config`
傳入的檔案讀取。

```sh
llavon-lora train \
  --model-config /models/ime/config.json \
  --model /models/ime \
  --train-data local-typing-tokens.jsonl \
  --output-dir output/ime-lora \
  --pad-token-id 0 \
  --max-seq-length 4096 \
  --target-modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --rank 16 \
  --alpha 32 \
  --dropout 0.05 \
  --batch-size 8 \
  --learning-rate 5e-4 \
  --warmup-steps 50 \
  --max-steps 500 \
  --dtype bfloat16 \
  --device cuda
```

同一個 batch 的 `--batch-size` 筆樣本會依序以 first-fit 塞進長度不超過
`--max-seq-length` 的列，樣本之間以文件遮罩隔開，位置編號各自從 0 開始；
loss 位置與權重和一列一筆時相同，只是少了 padding。

`--target-modules` 是必填，永遠不會從內建表推斷。支援的 projection 有
`q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate_proj`、`up_proj` 與
`down_proj`。

`--no-candidate-loss` 會停用候選字限制，使用一般 LLM 的全詞彙 causal
cross entropy：位置 `p - 1` 預測 `labels[p]`，softmax 分母包含完整詞彙表。
`labels == -100`、`loss_weights` 與 `attention_mask` 仍照常生效，loss 仍為
有效位置的加權平均。函式庫呼叫端可設定 `TrainConfig.UseCandidateLoss = false`；
預設為 `true`，保留候選字 loss。

`--device` 接受 `auto`、`cpu`、`cuda` 與 `mps`。`auto` 會依序選擇 CUDA（含
ROCm）、MPS 與 CPU；`mps` 只在 Apple Silicon 的 macOS 上可用，且目前限定
`--dtype float32`。`llavon-lora devices [--json]` 會列出可用的後端與目前使用
的 LibTorch，用來確認 GPU 是否被正確偵測。

## GPU 執行階段

發行版只內附 CPU LibTorch。CUDA LibTorch 由使用者明確執行子命令下載，trainer
不會在訓練時自動下載：

```powershell
llavon-lora runtime list [--json]
llavon-lora runtime install --backend cuda [--json]
llavon-lora runtime remove --backend cuda
```

支援 Windows x64（`TorchSharp-cuda-windows`）與 Linux x64（`TorchSharp-cuda-linux`）。
`install` 不寫死任何套件清單或雜湊：它從 `Directory.Build.props` 的
`TorchSharpVersion` 找到對應 TorchSharp CUDA 套件的 nuspec，依其相依性找出
`libtorch-cuda-*-<rid>`（版本必須等於 `LibTorchVersion`），再從該套件的 nuspec
列出所有 `-partN` 分割套件（Windows 約 2.9 GB，Linux 解開後約 5.7 GB），並由 NuGet
catalog 取得每個套件的大小與 SHA-512。下載後逐一比對，只解出
`runtimes/<rid>/native` 與 `fragments/<rid>/native`，再把分段的大型檔案接回並以
套件附帶的 SHA-256 驗證。
這些檢查用來擋下傳輸損毀與錯誤檔案，信任範圍與 `dotnet restore` 相同，不防範
NuGet 來源本身被竄改。`LLAVON_LORA_NUGET_SOURCE` 可指定其他 NuGet v3 服務索引。

完成的套件會被記錄（含其雜湊），中斷（含 Ctrl+C）後重新執行即可從下一個套件繼續；
全部完成後才會移到正式目錄。`--json` 會逐行輸出 `progress` 事件，最後輸出
`installed` 事件。

預設位置是 `%LocalAppData%\llavon-lora\runtimes\libtorch-<版本>-cuda-<rid>`（Linux 為
`~/.local/share/llavon-lora/runtimes`），
可用 `--runtime-root DIR` 或 `LLAVON_LORA_RUNTIME_ROOT` 改變；`train` 與 `devices`
也接受同一個選項。目錄名稱包含 LibTorch 版本，因此 trainer 更新時只要 TorchSharp
版本不變，就能沿用已下載的執行階段。

`--device cuda` 時若沒有安裝執行階段（且這個 build 也沒有內附 GPU LibTorch），
trainer 會直接報錯並提示安裝指令；`--device auto` 會在已安裝時使用它，否則退回
內附的 CPU LibTorch；`cpu` 永遠使用內附版本。`--torch-lib-dir` 與
`LLAVON_LORA_TORCH_LIB` 的優先順序高於已安裝的執行階段。

TorchSharp 依名稱載入 `torch_cpu` 時，.NET 會先以完整路徑探測程式目錄，若那裡有
CPU 版函式庫就會和 GPU 版同時載入而失敗。因此 Windows 與 Linux 的 CPU 建置把內附的
LibTorch 放在 `libtorch/` 子目錄（不列入 deps.json），由 trainer 在 TorchSharp
初始化前以完整路徑預先載入 CPU 版或 GPU 執行階段其中之一。ROCm 沒有 NuGet 套件，仍維持
`--torch-lib-dir` 與 `rocm-linux` 建置的方式。

學習率在選用的線性 warmup 之後保持固定。`--max-steps` 只會停止訓練，不會產生
cosine decay 週期。

`--train-until-remembered` 會在每一輪後以候選字限制重新檢查全部訓練資料；已通過的
資料不再參與下一輪訓練，但仍會接受後續檢驗，若再次答錯便重新加入訓練，直到
每筆資料都通過檢驗才停止。若同一個 causal input prefix 對應不同答案，
訓練器會輸出警告並停止，避免無法收斂的無限訓練；明確設定的 `--max-steps` 仍是
安全上限。

`--only-train-incorrect` 會在每輪前後檢驗全部資料，並且只讓答錯的字參與下一輪
loss；答對的字仍會繼續接受檢驗。此選項不會改變 epoch 數量，也不會自動啟用
`--train-until-remembered`，兩者可分別或同時使用。

搭配 `--no-candidate-loss` 時，上述兩個選項都以全詞彙 argmax 檢驗答案，
不再以候選字限制判定是否答對。

若省略 `--alpha`，CLI 會使用 `2 * rank`。這遵循 Shuttleworth 等人的頻譜分析
建議；明確傳入 `--alpha` 仍可覆寫，方便做控制實驗。

輸出包含 `adapter_model.safetensors`、`adapter_config.json` 與
`training_state.json`。adapter 名稱與設定遵循 PEFT 的 Llama LoRA 慣例。基礎
權重保持凍結，不會複製到 adapter。

## 降低 LoRA 遺忘

`stabilize-adapter` 直接套用論文的介入公式：找出每個權重矩陣排名最高的 intruder
dimension，將其奇異值乘上 `scale`。預設 `scale=0.9` 是論文測試中對下游表現影響
較保守的設定。輸出仍是一般 PEFT LoRA adapter，可直接交給 `export-gguf` 或載入
推論，不需要修改基礎模型。

```powershell
llavon-lora stabilize-adapter `
  --model model `
  --adapter output/ime-lora `
  --output-dir output/ime-lora-stabilized `
  --scale 0.9

llavon-lora export-gguf `
  --model-config model/config.json `
  --model model `
  --vocab-file ime_vocab.json `
  --adapter output/ime-lora-stabilized `
  --outfile output/ime-lora-stabilized-f16.gguf
```

為了精確表示介入後的矩陣，若找到 intruder，輸出 adapter 的 rank 會增加 1，並
同步調整 alpha 以保持原本的 `alpha / rank` scaling；沒有找到 intruder 時則原樣
輸出。`stabilization_state.json` 會記錄所有被檢查的矩陣與實際介入數量。建議仍用
驗證集比較原始與 stabilized adapter，再決定部署版本。

### 頻譜診斷

`analyze-spectrum` 實作論文 *LoRA vs Full Fine-tuning: An Illusion of
Equivalence* 的 intruder dimension 檢測。它先依 `alpha / rank` 把 adapter merge
到每個基礎投影，再比較 fine-tuned 與 pre-trained 權重的左奇異向量。若某個
fine-tuned 奇異向量與所有 pre-trained 奇異向量的最大絕對 cosine similarity
小於 `epsilon`，即計為 intruder dimension。預設值對應論文的 `top-k=10` 與
`epsilon=0.5`。

```powershell
llavon-lora analyze-spectrum `
  --model model `
  --adapter output/ime-lora `
  --top-k 10 `
  --epsilon 0.5 `
  --json > output/ime-lora/spectral-report.json
```

文字模式會輸出總數及含 intruder 的矩陣；`--json` 會另外包含每個 top-k 維度的
最大 cosine、intruder rank 與奇異值。比較下游分數相近的 adapters 時，可依論文
建議優先選 intruder 較少者。SVD 在 CPU 以 float32 執行，且分片 checkpoint 只會
載入 adapter 實際作用的權重，但大型模型仍可能需要較長分析時間。

## 匯出 GGUF

`export-gguf` 會轉換 Hugging Face checkpoint，並可選擇合併 PEFT LoRA adapter。
匯出器與量化器都在 CLI 處理程序內執行：不會呼叫 Python、`llama-quantize` 或
任何其他執行檔。GGUF 寫入實作於 `Llavon.Lora.Core`；Q4_K_M 與其他 llama.cpp
量化型別使用固定版本的 `LLamaSharp.Backend.Cpu` NuGet 套件。

完整詞彙仍由呼叫端擁有，必須透過 `--vocab-file` 提供；函式庫內不會編入任何
詞彙或輸入法表。詞彙檔可另外提供與 `tokens` 等長的 `token_types`（llama.cpp
token type，1–6）與 `add_bos_token`；省略時依 token 文字推斷型別，且
`add_bos_token` 為 `true`。

checkpoint 設定 `tie_word_embeddings` 且沒有 `lm_head.weight` 時，GGUF 不寫入
`output.weight`，由 llama.cpp 共用 `token_embd.weight`。`--context-length` 可覆寫
寫入 GGUF 的 `llama.context_length`，預設為 `max_position_embeddings`。

```powershell
llavon-lora export-gguf `
  --model-config model/config.json `
  --model model/model.safetensors `
  --vocab-file ime_vocab.json `
  --adapter output/ime-lora `
  --outfile output/ime-lora-f16.gguf `
  --quantize Q4_K_M `
  --quantized-outfile output/ime-lora-Q4_K_M.gguf
```

在發行自動化中使用 `--expected-outfile-sha256` 與
`--expected-quantized-sha256`，讓轉換意外變動時直接失敗。已部署基礎模型的回歸
值為：

- F16: `788e435fb4f7a07a826baf499127b5c91d8c4d3df6f4fea17b4c9379878f20f6`
- Q4_K_M: `e0205904a65b735ed735b709d5e1502ebbe31fbd1393042573af9843d39e2ab8`

## 發佈

release workflow 會給每次發行一個 Asia/Taipei（UTC+8）的 CalVer，格式為
`YYYY.MM.DD.GITHUB_RUN_NUMBER`。例如 `2026.09.22.37` 是 2026-09-22 的第 37 次
release workflow 執行。相同版本會內嵌到每個平台的產物中，且不需載入 Torch
即可查詢：

```sh
llavon-lora --version --json
```

自動發行會發佈 Windows x64、Linux x64 與 macOS Arm64 的 CPU 產物。滾動的
`latest` 發行包含 `latest.json`；其下載 URL 永遠指向不可變的 CalVer 發行，並
包含 SHA-256 與位元組大小等中繼資料。

發行產物使用 .NET 單檔發佈。受控組件會打包進 `llavon-lora`；其餘原生 payload
依 RID 篩選（Windows 為 `.dll`、Linux 為 `.so`、macOS 為 `.dylib`）。

Windows 發行版另外包含一個小型的 NativeAOT 網頁安裝器。它會在下載所選壓縮檔
前，先把本機 `llavon-lora-manifest.json` 與不可變的發行 manifest 比對，拒絕
大小或 SHA-256 不符者，並只在新壓縮檔驗證通過後取代已安裝的 trainer。

CPU、self-contained：

```sh
dotnet publish src/Llavon.Lora.Cli/Llavon.Lora.Cli.csproj \
  -c Release -r linux-x64 --self-contained true \
  -p:PublishSingleFile=true -p:DebugType=None \
  -p:TorchBackend=cpu -o artifacts/linux-x64-cpu
```

CUDA 刻意不包含在自動發行中：TorchSharp 啟用 CUDA 的 LibTorch 執行階段有數
GB，不適合作為預設下載。開發者仍可手動建立本機 CUDA 發佈：

```powershell
dotnet publish src/Llavon.Lora.Cli/Llavon.Lora.Cli.csproj `
  -c Release -r win-x64 --self-contained true `
  -p:TorchBackend=cuda-windows -o artifacts/win-x64-cuda
```

Linux CUDA 使用 `-p:TorchBackend=cuda-linux`。這些 CUDA 發佈會還原預先建置的
原生二進位檔，不會呼叫 NVCC。請分開發佈 CPU 與 CUDA 壓縮檔，不要把兩種後端
合併。

ROCm 也刻意不包含在自動發行中，原因相同（會多出數 GB）。AMD GPU 訓練請在本機
發佈：

```sh
scripts/fetch-libtorch-rocm.sh
dotnet publish src/Llavon.Lora.Cli/Llavon.Lora.Cli.csproj \
  -c Release -r linux-x64 --self-contained true \
  -p:TorchBackend=rocm-linux -o artifacts/linux-x64-rocm
```

`fetch-libtorch-rocm.sh` 會下載 PyTorch 官方的 ROCm LibTorch
（`2.10.0+rocm7.0`，ABI 與 TorchSharp 0.106 的 LibTorch 2.10 相符）到
`~/.cache/llavon-lora`，共約 9.4 GB，內含 rocBLAS 與 hipBLASLt 的 kernel
資料庫（不含 SDPA 使用的 aotriton 影像；ROCm 上的 SDPA 能否退回一般實作尚未驗證）。發佈時會把
LibTorch 複製到輸出目錄（同一檔案系統會使用硬連結），因此產物約 9.5 GB，但
執行時不需要額外參數；ROCm 的執行階段程式庫也一併內附，只需要顯示卡驅動程式。
`TorchBackend=rocm-linux` 僅限 Linux。

若想讓 LibTorch 留在應用程式目錄外，可改用 `--torch-lib-dir` 或
`LLAVON_LORA_TORCH_LIB` 指向該目錄，並在沒有內附 LibTorch 的建置上執行
（`TorchBackend=rocm-linux` 搭配尚未下載的 LibTorch 即屬此類）。已經內附
LibTorch 的建置不能切換到另一份：同一個處理程序載入兩份 LibTorch 會因為重複
註冊 kernel 而直接中止，CLI 會事先拒絕這種組合。

若想縮小 Windows 安裝器的 payload，可改發佈 framework-dependent，並由安裝器
提供 .NET 執行階段的前置需求：

```powershell
dotnet publish src/Llavon.Lora.Cli/Llavon.Lora.Cli.csproj `
  -c Release -r win-x64 --self-contained false `
  -p:TorchBackend=cpu -o artifacts/win-x64-cpu-framework-dependent
```

Native AOT 與 trimming 刻意停用，因為 TorchSharp 目前不保證與這兩種模式相容。

在實作 FP32 optimizer master weights 或正確的 AMP 之前，Float16 訓練會被
拒絕。Float16 仍適用於僅供測試的推論階段；訓練請使用 float32 或 bfloat16。

## 以函式庫使用

參考 `src/Llavon.Lora.Core/Llavon.Lora.Core.csproj`，即可重用資料集驗證、
safetensors I/O、Llama/LoRA 模型或受限 loss API。呼叫 GGUF 量化的應用程式必須
參考一個 LLamaSharp 後端；CLI 使用 `LLamaSharp.Backend.Cpu`。C++ 輸入法通常
應以子處理程序方式呼叫 CLI，讓 CUDA 失敗與 GPU 記憶體生命週期與輸入法處理
程序隔離。
