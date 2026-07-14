# GPU 運算伺服器與邊緣裝置規劃報告

調查日期：2026-07-14  
用途：提供主管理解公司未來 AI 視覺與報告系統需求，並在不同投資層級中選擇合適方案。  
語言策略：主管版以繁體中文為主，保留必要英文技術詞彙，例如 `VLM`、`LLM`、`CUDA`、`Docker`、`NVIDIA Container Toolkit`、`VRAM`。

---

## 1. 執行摘要

目前專案使用 YOLO 輕量模型做物件偵測，現階段訓練需求不重，但未來若要做到「影片切幀 + VLM 回饋 + OCR + RAG + LLM 報告生成」，主要瓶頸會從 CPU 轉移到 GPU VRAM。

本報告建議將採購決策拆成三個層級：

| 層級 | 定位 | 預估整機預算 | 適合工作 | 主要限制 |
|---|---:|---:|---|---|
| Experiment 入門實驗 | 符合目前 20,000 TWD 左右整機預算 | 約 18,000-22,000 TWD | YOLO 訓練、OCR、RAG、小型 LLM、少量 VLM 測試 | 7B VLM 與多人同時跑 GPU 會吃緊 |
| Mid 實驗到部署 | 未來真正要上線服務的最低建議 | 約 25,000-35,000 TWD | 16GB VRAM、YOLO + OCR + 小/中型 VLM、內部推論服務 | 可能超過目前 20,000 TWD 整機預算 |
| Expert 研發投入 | 公司全面投入 AI 研究與應用 | 約 60,000-120,000+ TWD | 24GB-32GB+ VRAM、大模型、長影片、多使用者服務 | 明顯超出目前預算，但最能避免一年內重買 |

邊緣裝置部分，5,000 TWD 預算應定位為「robot arm 旁邊的 camera/control gateway」，負責攝影機、狀態收集、快取、簡單 YOLO/OCR 或斷線備援。若期待在邊緣端本地跑 VLM/LLM，較合理的目標會是 Jetson Orin Nano Super 等級，但預算會高於 5,000 TWD。

---

## 2. 目前專案狀態

目前 workspace 已具備 YOLO 訓練與部署基礎：

- 使用 Docker workflow，`docker/compose.yaml` 已建立 `/workspace` 掛載與 YOLO 容器環境。
- 目前模型包含：
  - `models/pretrained/yolo26n.pt`，約 5.5 MB。
  - `models/pretrained/yolov8n.pt`，約 6.5 MB。
- 目前資料集是單一類別 `pin`，`dataset.yaml` 為 Ultralytics YOLO 格式。
- 主要腳本已存在：
  - `scripts/train_yolo.py`
  - `scripts/validate_yolo.py`
  - `scripts/test_yolo.py`
  - `scripts/deploy_detect.py`
- Jetson Nano 部署文件已存在，但 Jetson Nano 屬於舊平台，較適合輕量 YOLO 推論，不適合作為主要訓練機或 VLM/LLM 主機。

結論：目前 YOLO26n / YOLOv8n 這類 nano model 不需要很高階 GPU；真正的採購理由不是現在的 YOLO，而是未來影片、OCR、VLM、RAG、LLM 報告系統。

---

## 3. 未來工作負載定義

主管需要理解的重點：未來系統不是單一 object detection model，而是多模型 pipeline。

### 3.1 影片與平台狀態回饋

目標：

- 從攝影機或平台錄影中擷取 frame。
- 將 frame 與設備狀態、robot arm status、alarm log、production status 結合。
- 使用 VLM 或 OCR + RAG + LLM 產生文字報告。

建議 pipeline：

1. Camera/video input。
2. Frame sampling，例如每秒 1 frame、事件前後 5-10 秒、或由 YOLO 觸發 keyframe。
3. YOLO/OCR 做第一層快速判斷。
4. VLM 分析少量關鍵 frame，而不是分析每一張 frame。
5. RAG/LLM 讀取平台狀態、SOP、異常處理紀錄。
6. 產出報告：異常摘要、可能原因、建議處置、截圖證據。

### 3.2 VLM 圖像理解與檢測

VLM 不一定取代 YOLO。更合理的定位是：

- YOLO：快速、穩定、可訓練、適合固定物件位置與工業檢測。
- VLM：理解畫面語意、讀取圖表/文字、分析狀態、產生可讀報告。

例如：

- YOLO 偵測 pin、零件、治具位置。
- OCR 讀取畫面上的狀態字、error code、儀表數值。
- VLM 判斷「畫面是否符合 SOP」或「為什麼這段影片看起來異常」。

### 3.3 OCR + RAG + LLM 報告系統

這是目前最接近 workstation report system 的方向。

可行架構：

- OCR：讀取設備畫面、報表、log screenshot、表格。
- RAG：查詢內部 SOP、異常對策、過去維修紀錄。
- LLM：整理成主管/工程師可讀報告。
- VLM：處理 OCR 讀不穩、需要理解版面或圖像語意的畫面。

這類任務對 GPU 的需求中等，但對 VRAM 和多使用者排程很敏感。

---

## 4. 模型大小與 VRAM 需求

以下為採購用估算，實際值會受解析度、batch size、context length、量化格式、同時使用人數影響。

| 模型/任務 | 常見模型 | 參數/模型大小 | 建議 VRAM | 適合硬體 |
|---|---|---:|---:|---|
| YOLO nano/small 訓練 | YOLO26n, YOLOv8n/s | 幾 MB 到數十 MB | 4-8GB 可開始 | RTX 3060/4060 以上 |
| OCR | PaddleOCR, EasyOCR, TrOCR 類 | 小到中 | CPU 或 4-8GB | 入門 GPU 或 CPU |
| Embedding/RAG | bge/e5/jina 類 embedding | 小型模型 | CPU 或 4-8GB | 入門機可跑 |
| 小型 LLM | 1.5B-4B quantized | 約 1-4B | 4-8GB | 8GB GPU 或 CPU+RAM |
| 7B LLM | Qwen/Llama/Gemma 7B 級 | FP16 權重約 14GB，加 KV cache | 8-16GB 量化；24GB 較舒服 | 16GB GPU 起跳較合理 |
| 7B VLM | Qwen2.5-VL-7B | 影像/影片 token 會增加記憶體 | 16GB 可實驗；24GB 較穩 | Mid/Expert |
| 32B/72B VLM | Qwen2.5-VL-32B/72B | 大型多模態模型 | 24GB 不足，需多 GPU 或雲端 | Expert 或 cloud |

判斷原則：

- YOLO training 看的是 CUDA compute 與 batch size。
- VLM/LLM inference 首先看 VRAM。
- 影片任務不能把整段影片直接丟給 VLM，應先切幀、篩選、壓縮，再把少量關鍵 frame 給 VLM。
- 多人同時使用時，即使單一模型能跑，VRAM 也會被多個 container/job 拆掉。

---

## 5. 重要技術依據

### 5.1 YOLO 與 Docker

Ultralytics 官方文件指出 YOLO 可透過 pip、conda、Git clone 或 Docker 安裝，Docker 可提供隔離環境，避免本機安裝衝突。文件也提供 Python 介面，可載入 pretrained YOLO、訓練、驗證、推論與匯出 ONNX。

來源：[Ultralytics Quickstart](https://docs.ultralytics.com/quickstart/)

### 5.2 NVIDIA Docker GPU Runtime

NVIDIA Container Toolkit 官方文件要求 Linux host 安裝 NVIDIA driver，並使用 `nvidia-ctk runtime configure --runtime=docker` 設定 Docker runtime，讓 container 能存取 GPU。

來源：[NVIDIA Container Toolkit install guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

### 5.3 VLM 能力

Qwen2.5-VL 官方 model card 說明其能力包含：

- 分析影像中的文字、圖表、icon、layout。
- 長影片理解與事件定位。
- 以 bounding box 或 point 做 visual localization。
- 針對 invoice、form、table 等資料產生 structured output。
- 支援 vLLM、SGLang、Docker Model Runner 與 quantization 生態。
- 模型大小包含 3B、7B、72B。

來源：[Qwen2.5-VL-7B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)

Qwen2.5-VL technical report 也指出，該系列針對 document parsing、long-video comprehension、object localization 有明顯強化，適合本案的影片回饋與報告生成方向。

來源：[Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923)

---

## 6. GPU 與硬體規格重點

### 6.1 VRAM 是最重要採購指標

對本案而言，GPU 選擇優先順序：

1. VRAM 容量。
2. CUDA / PyTorch / Docker 生態相容性。
3. 功耗與 PSU。
4. 推論吞吐與訓練速度。
5. 價格與台灣供貨。

8GB VRAM 可做 YOLO、OCR、小型 LLM，但 VLM 與多人共用會很快碰到限制。16GB VRAM 是比較實際的中階門檻。24GB 以上才比較像「研發與部署兼顧」的長期平台。

### 6.2 候選 GPU

| GPU | VRAM | 官方功耗 | 官方建議系統電源 | 適合定位 | 備註 |
|---|---:|---:|---:|---|---|
| RTX 3060 12GB | 12GB GDDR6 | 170W | 550W | Experiment | 新品供貨需確認；VRAM 比 4060 8GB 更適合 AI 實驗 |
| RTX 4060 Ti 16GB | 16GB GDDR6 | 165/160W | 550W | Mid | 16GB VRAM，功耗較低，仍是可行中階選項 |
| RTX 5060 Ti 16GB | 16GB GDDR7 | 180W | 600W | Mid | 新架構，16GB VRAM，適合小型 VLM/LLM 推論與 YOLO |
| RTX 4090 | 24GB GDDR6X | 450W | 850W | Expert | 24GB VRAM，成熟但整機成本高 |
| RTX 5090 | 32GB GDDR7 | 575W | 1000W | Expert | 32GB VRAM，最有餘裕，但成本與散熱/電力需求高 |

官方規格來源：

- [NVIDIA RTX 3060 official specs](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3060-3060ti/)
- [NVIDIA RTX 4060 Ti official specs](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4060-4060ti/)
- [NVIDIA RTX 5060 Ti official specs](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/)
- [NVIDIA RTX 4090 official specs](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/)
- [NVIDIA RTX 5090 official specs](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/)

---

## 7. 三個伺服器方案

### 7.1 Experiment 入門實驗方案

定位：先把 YOLO、OCR、RAG、小型 LLM、少量 VLM 測試跑起來，控制成本。

預估整機預算：約 18,000-22,000 TWD。

建議硬體：

| 零件 | 建議 |
|---|---|
| GPU | RTX 3060 12GB 新品/舊款新品優先；若無供貨則 RTX 4060 8GB 或等級相近 NVIDIA GPU |
| CPU | Intel i5 / Ryzen 5 等級，6 core 以上 |
| RAM | 32GB 起跳 |
| SSD | 1TB NVMe |
| PSU | 550W-650W，80+ Bronze/Gold |
| OS | Ubuntu 22.04/24.04 LTS |
| Runtime | Docker, CUDA driver, NVIDIA Container Toolkit |

可以做：

- 目前 YOLO26n / YOLOv8n 訓練與驗證。
- 小型 OCR pipeline。
- 小型 embedding + RAG。
- 3B/4B 小模型或 7B quantized LLM 的初步測試。
- 少量圖片 VLM 測試。

不適合：

- 兩人同時跑重 GPU job。
- 長影片 VLM 分析。
- 7B VLM 長 context 或高解析度多圖服務。

結論：如果主管希望嚴守 20,000 TWD 整機預算，這是最誠實的起點，但它比較像「建立 AI 工作站能力」，不是完整部署主機。

### 7.2 Mid 實驗到部署方案

定位：真正開始做 workstation report system 的最低建議等級。

預估整機預算：約 25,000-35,000 TWD，依台灣 GPU 價格浮動。

建議硬體：

| 零件 | 建議 |
|---|---|
| GPU | RTX 5060 Ti 16GB 優先；或 RTX 4060 Ti 16GB |
| CPU | Intel i5/i7 或 Ryzen 5/7，8 core 左右較佳 |
| RAM | 64GB 較佳，最低 32GB |
| SSD | 1TB NVMe 起跳，建議保留第二顆資料碟 |
| PSU | 650W Gold 以上 |
| Network | 1GbE 可用，若影片資料大則建議 2.5GbE |
| Runtime | Docker Compose + NVIDIA Container Toolkit + SSH/Jupyter/VS Code remote |

可以做：

- YOLO 訓練與部署。
- OCR + RAG + LLM 報告服務。
- Qwen2.5-VL-3B / 7B quantized 圖像推論實驗。
- 影片切幀後，對 keyframe 做 VLM 分析。
- 一人訓練、一人跑輕量推論，需排程管理。

仍需注意：

- 16GB VRAM 可以做很多事，但不是無限制。
- 7B VLM 在高解析度、多圖、長影片情境仍可能爆 VRAM。
- 若兩人同時跑 VLM/LLM，需 queue 或固定服務容器。

結論：若公司認為未來一定會做 OCR + RAG + LLM + video frame feedback，Mid 是最合理的正式起步；但它大機率需要超過 20,000 TWD。

### 7.3 Expert 研發投入方案

定位：公司確認要全面投入 AI 研發與應用，不希望很快被硬體限制卡住。

預估整機預算：約 60,000-120,000+ TWD。

建議硬體：

| 零件 | 建議 |
|---|---|
| GPU | RTX 4090 24GB、RTX 5090 32GB，或 workstation/datacenter GPU |
| CPU | Ryzen 9 / Intel i9 / workstation CPU |
| RAM | 128GB 建議 |
| SSD | 2TB NVMe + 資料碟 |
| PSU | 1000W 以上，視 GPU 而定 |
| Cooling | 高風量機殼、穩定散熱 |
| Runtime | Docker Compose / Kubernetes-like queue 可後續導入 |

可以做：

- 較穩定的 7B/14B LLM/VLM 推論。
- 較長 context 的 RAG。
- 大量 video keyframe 批次分析。
- 多使用者共享。
- 未來微調、LoRA、較大 batch YOLO 訓練。

仍需注意：

- 32B/72B VLM 仍可能需要多 GPU 或 cloud。
- 4090/5090 功耗高，辦公室電力、散熱、噪音要評估。
- 消費卡不等於企業級服務卡，長時間 24/7 服務需考慮維護。

結論：Expert 是策略投資，不是目前 20,000 TWD 預算內方案。

---

## 8. 邊緣裝置方案

### 8.1 5,000 TWD 內：Robot Arm Gateway

定位：邊緣端先做資料擷取、簡單判斷、斷線緩存，不強行承諾本地 VLM/LLM。

可採方向：

- Raspberry Pi 5 / ARM SBC。
- 二手或入門 x86 mini PC。
- 工業小主機，若環境需要更穩定 I/O。

可做：

- Camera capture。
- Robot arm status / PLC / serial / Modbus / API 狀態收集。
- 本地快取 frame 與 log。
- 輕量 YOLO / OCR 或 OpenCV 規則。
- 網路可用時送到主 server 分析。
- 網路斷線時保留最近事件與截圖，恢復後補傳。

不建議承諾：

- 本地穩定跑 7B VLM。
- 本地長影片 VLM 分析。
- 本地完整 RAG + LLM 報告服務。

### 8.2 Edge AI 升級：Jetson Orin Nano Super

若主管希望邊緣端真的能跑 AI 模型，建議把 Jetson Orin Nano Super 作為升級選項。

NVIDIA 官方規格：

- 67 INT8 TOPS。
- 8GB 128-bit LPDDR5。
- 102 GB/s memory bandwidth。
- 7W-25W power。
- 官方價格標示 249 USD。
- 定位為 generative AI edge computer，支援 LLM、VLM、Vision Transformer 等模型。

來源：[NVIDIA Jetson Orin Nano Super Developer Kit](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/nano-super-developer-kit/)

判斷：

- Jetson Orin Nano Super 比舊 Jetson Nano 適合 AI edge。
- 但 8GB RAM 仍然限制 VLM/LLM 大小。
- 它適合小模型、量化模型、事件式推論，不適合取代主伺服器。

---

## 9. 系統架構建議

### 9.1 Server 架構

建議伺服器上至少跑以下 container/service：

| Service | 用途 |
|---|---|
| YOLO training/inference container | 現有 YOLO 工作流 |
| OCR service | 畫面文字、表格、error code |
| VLM service | 關鍵 frame/image understanding |
| LLM service | 報告生成、摘要、問答 |
| Vector DB / FAISS / Qdrant | SOP、歷史紀錄、文件檢索 |
| Storage | 圖片、影片、模型、報告 |
| Monitoring | GPU 使用率、VRAM、job status |

### 9.2 多使用者策略

需求：「至少兩個人可以 training/running/access，且可能同時使用。」

建議：

- 每位使用者用 SSH + tmux 或 VS Code Remote。
- Docker container 以 project/user 分開。
- GPU job 需要排程：
  - 入門方案：人工約定時段。
  - Mid 方案：用簡單 queue script 或 Docker profile 管理。
  - Expert 方案：可導入更正式的 job scheduler。
- `nvidia-smi` 作為基本監控工具。
- 對 VLM/LLM 推論服務設定固定 port，例如 `8000` 或 `30000`，避免使用者各自啟動重複模型占滿 VRAM。

### 9.3 網路不穩定時的邊緣備援

因 robot arm 現場可能有網路問題，邊緣裝置應具備：

- Local frame buffer。
- Local event log。
- 低解析度 preview。
- 本地簡單判斷：例如 motion、ROI、YOLO tiny/nano、OCR keyword。
- 網路恢復後補傳。

核心原則：邊緣端負責「不要漏資料」，主 server 負責「重模型分析」。

---

## 10. 採購與價格參考

### 10.1 台灣採購來源

由於 GPU 價格波動大，採購前需在同一天確認。

建議採購查價來源：

- [原價屋線上估價](https://www.coolpc.com.tw/evaluate.php)
- [PChome 搜尋 RTX 5060 Ti 16G](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=RTX%205060%20Ti%2016G&page=1&sort=sale/dc)
- [momo 搜尋 RTX 5060 Ti 16G](https://www.momoshop.com.tw/search/searchShop.jsp?keyword=RTX%205060%20Ti%2016G)
- [NVIDIA Marketplace / buying options](https://marketplace.nvidia.com/)

本次報告不把台灣零售價格寫死為最終報價，原因是 2026 年 GPU 與 RAM/VRAM 價格波動明顯，且不同品牌顯卡價格差異很大。

### 10.2 國際價格與市場觀察

RTX 5060 Ti 16GB 的美國 MSRP 曾被報導為 429 USD，但實際零售價常因供需、關稅、通路而高於 MSRP。2026 年 GPU 市場也受到記憶體供應緊張影響，部分 mid-range GPU 價格偏高。

參考：

- [The Verge: RTX 5060 Ti launch price and specs](https://www.theverge.com/news/648705/nvidias-rtx-5060-ti-gpu-pricing-release-date)
- [PC Gamer GPU price watch, July 2026](https://www.pcgamer.com/hardware/graphics-cards/graphics-card-price-watch-deals/)
- [Tom's Hardware RTX 5060 Ti buying guide](https://www.tomshardware.com/pc-components/gpus/where-to-buy-nvidias-rtx-5060-ti-graphics-card-as-16gb-and-8gb-flavors-hit-the-shelves)

---

## 11. 風險與決策表

| 風險 | Experiment | Mid | Expert |
|---|---|---|---|
| 超出 20,000 TWD | 低 | 中到高 | 必然 |
| YOLO 訓練 | 可行 | 可行且較快 | 可行且有餘裕 |
| OCR + RAG + LLM | 可行，但小模型優先 | 可行 | 可行且較穩 |
| 7B VLM | 勉強或需量化/降解析 | 可實驗到初步部署 | 較穩 |
| 長影片 VLM | 不建議 | 需切幀與篩選 | 可做更多批次 |
| 兩人同時 GPU job | 不建議 | 可排程 | 較可行 |
| 未來擴充性 | 低 | 中 | 高 |

---

## 12. 建議的 roadmap

### 0-1 個月：建立 baseline

- 完成 YOLO 訓練/驗證流程標準化。
- 建立 Docker GPU smoke test checklist：
  - `nvidia-smi`
  - Docker GPU access
  - PyTorch CUDA available
  - YOLO one-epoch smoke training
- 建立一個最小 OCR + report demo。

### 1-3 個月：OCR + RAG + LLM 報告系統

- 收集設備 screenshot、log、SOP。
- 建立 OCR parser。
- 建立 RAG 文件庫。
- 讓 LLM 產生固定格式報告：
  - 發生時間
  - 畫面狀態
  - OCR/平台狀態
  - 可能原因
  - 建議處理
  - 圖片證據

### 3-6 個月：VLM 影像與影片回饋

- 導入 Qwen2.5-VL-3B/7B 或同級 VLM。
- 比較 OCR-only vs OCR + VLM 報告品質。
- 建立 video keyframe sampling 策略。
- 建立錯誤案例資料集，評估 VLM 是否真的改善報告。

### 6-12 個月：Robot arm edge deployment

- Edge gateway 收集 camera + robot status。
- 網路穩定時送 server 推論。
- 網路不穩定時本地快取與輕量判斷。
- 若需求確認，再升級 Jetson Orin Nano Super 或更高等級 edge AI。

---

## 13. 主管決策建議

本報告保持三方案中立，但技術結論如下：

- 若公司只想控制成本、先做 proof of concept：選 Experiment。
- 若公司真的想做 OCR + RAG + LLM report system 並走向部署：選 Mid。
- 若公司已確定 AI 是未來核心研發方向：選 Expert。

目前 20,000 TWD 整機預算比較接近 Experiment。若希望真正支援 VLM、影片 keyframe 分析、兩人同時使用，建議將主 server 預算提高到 Mid level，或保留 cloud GPU 作為大型模型短期測試備援。

Edge 5,000 TWD 的定位應是 gateway，不是完整 AI server。這樣對主管比較誠實，也能避免採購後發現邊緣端跑不動 VLM/LLM。

---

## 14. 下一版 PPTX 轉換建議

建議 PPT 頁面：

1. 標題：GPU 運算伺服器與邊緣部署規劃。
2. 為什麼現在需要 GPU server。
3. 目前 YOLO 專案狀態。
4. 未來 report system pipeline。
5. 模型大小與 VRAM 需求。
6. 三個伺服器方案總覽。
7. Experiment 方案。
8. Mid 方案。
9. Expert 方案。
10. Edge gateway 與 Jetson 升級方案。
11. 系統架構與多使用者策略。
12. 風險與限制。
13. Roadmap。
14. 採購查價與參考來源。
15. 決策頁：主管選擇哪個投資層級。

---

## 15. 參考來源

| 主題 | 來源 |
|---|---|
| YOLO Docker / train / val / export | [Ultralytics Quickstart](https://docs.ultralytics.com/quickstart/) |
| Docker GPU runtime | [NVIDIA Container Toolkit install guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) |
| Qwen2.5-VL model card | [Qwen2.5-VL-7B-Instruct on Hugging Face](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) |
| Qwen2.5-VL technical report | [arXiv: Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923) |
| RTX 3060 official specs | [NVIDIA RTX 3060 Family](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3060-3060ti/) |
| RTX 4060 Ti official specs | [NVIDIA RTX 4060 Ti and 4060](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4060-4060ti/) |
| RTX 5060 Ti official specs | [NVIDIA RTX 5060 Family](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/) |
| RTX 4090 official specs | [NVIDIA RTX 4090](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/) |
| RTX 5090 official specs | [NVIDIA RTX 5090](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/) |
| Jetson Orin Nano Super official specs | [NVIDIA Jetson Orin Nano Super Developer Kit](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/nano-super-developer-kit/) |
| RTX 5060 Ti launch price/reporting | [The Verge](https://www.theverge.com/news/648705/nvidias-rtx-5060-ti-gpu-pricing-release-date) |
| GPU market price watch | [PC Gamer GPU price watch](https://www.pcgamer.com/hardware/graphics-cards/graphics-card-price-watch-deals/) |
| RTX 5060 Ti buying/availability discussion | [Tom's Hardware RTX 5060 Ti buying guide](https://www.tomshardware.com/pc-components/gpus/where-to-buy-nvidias-rtx-5060-ti-graphics-card-as-16gb-and-8gb-flavors-hit-the-shelves) |
| 台灣查價 | [原價屋線上估價](https://www.coolpc.com.tw/evaluate.php), [PChome 搜尋](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=RTX%205060%20Ti%2016G&page=1&sort=sale/dc), [momo 搜尋](https://www.momoshop.com.tw/search/searchShop.jsp?keyword=RTX%205060%20Ti%2016G) |
