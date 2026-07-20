# GPU 運算伺服器與邊緣裝置規劃報告

調查日期：2026-07-14  
用途：提供主管理解公司未來 AI 視覺與報告系統需求，並在不同投資層級中選擇合適方案。  
語言策略：主管版以繁體中文為主，保留必要英文技術詞彙，例如 `VLM`、`LLM`、`CUDA`、`Docker`、`NVIDIA Container Toolkit`、`VRAM`。

---

## 1. 執行摘要

目前專案使用 YOLO 輕量模型做物件偵測，現階段訓練需求不重，但未來若要做到「影片切幀 + VLM 回饋 + OCR + RAG + LLM 報告生成」，主要瓶頸會從 CPU 轉移到 GPU VRAM。

本報告依照更新後預算，建議將採購決策拆成三個層級。核心判斷是：`Mid` 應該作為公司正式部署與多人使用的主方案，`Experiment` 用來控制成本並保留完整 AI 工作站能力，`Expert` 則作為公司全面投入 AI 研發時的擴充方向。

| 層級 | 定位 | 預估整機預算 | 適合工作 | 主要限制 |
|---|---:|---:|---|---|
| Experiment 入門實驗 | 低於 200k，約 100k TWD 的完整 AI 工作站 | 約 106,000-110,000 TWD | YOLO 訓練、OCR、RAG、小型 LLM、16GB VRAM VLM 測試 | 單張 GPU；兩人同時跑重工作需排程 |
| Mid 實驗到部署 | 200k TWD 內的主建議，支援兩人與部署雛形 | 約 195,000-205,000 TWD | 雙 GPU、YOLO + OCR + RAG + LLM、VLM keyframe 分析、內部推論服務 | 每張 GPU 仍是 16GB VRAM，大 VLM 需量化或雲端備援 |
| Expert 研發投入 | 公司全面投入 AI research/application | 200,000 TWD 以上；本版示範約 420,000 TWD 起 | 32GB VRAM、大模型、本地 VLM/LLM 服務、較長影片與多人使用 | GPU 價格波動大；需評估電力、散熱、噪音與保固 |

邊緣裝置部分，更新後的 40,000 TWD 預算可以誠實定位為「robot arm 旁邊的 edge gateway」。建議優先使用現有控制電腦或通用 x86 industrial mini PC，負責攝影機、狀態收集、快取、輕量 YOLO/OCR 與斷線備援；大型 VLM/LLM 仍交給主 server。

---

## 2. 目前專案狀態

目前 workspace 已具備 YOLO 訓練與部署基礎：

- 使用 Docker workflow，`docker/compose.yaml` 已建立 `/workspace` 掛載與 YOLO 容器環境。
- 目前模型包含：
  - `models/pretrained/yolo26n.pt`，約 5.5 MB。
  - `models/pretrained/yolov8n.pt`，約 6.5 MB。
- 目前資料集是單一類別 `pin`，`dataset.yaml` 為 Ultralytics YOLO 格式。
- 主要腳本已存在：
  - `scripts/training/train_yolo.py`
  - `scripts/training/validate_yolo.py`
  - `scripts/training/test_yolo.py`
  - `scripts/inference/deploy_detect.py`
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
| RTX 5060 Ti 16GB | 16GB GDDR7 | 180W | 600W | 低成本 Experiment | 16GB VRAM 門檻，但台灣價格若接近 5070 Ti，CP 值會下降 |
| RTX 5070 Ti 16GB | 16GB GDDR7 | 300W | 750W | Experiment 主建議 | 目前約 100k 整機較合理的 GPU；YOLO、OCR、RAG、小型 VLM 都可實驗 |
| RTX 5080 16GB | 16GB GDDR7 | 360W | 850W | Mid 主 GPU | 推論與訓練吞吐較佳；但 VRAM 仍是 16GB，不等於大型 VLM 自由 |
| RTX 4090 24GB | 24GB GDDR6X | 450W | 850W | Expert 替代 | 若買得到合理新品或工業包裝，是 24GB VRAM 的務實選項 |
| RTX 5090 | 32GB GDDR7 | 575W | 1000W | Expert 主建議 | 32GB VRAM 最適合本地 7B/14B VLM/LLM 與較長 context，但價格、散熱、電力都要預留 |

官方規格來源：

- [NVIDIA RTX 5060 Ti official specs](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/)
- [NVIDIA RTX 5070 Ti official specs](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5070-family/)
- [NVIDIA RTX 5080 official specs](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5080/)
- [NVIDIA RTX 4090 official specs](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/)
- [NVIDIA RTX 5090 official specs](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/)

---

## 7. 三個伺服器方案

價格查核日：2026-07-14。以下金額以台灣通路即時查價作為規劃依據，實際採購前仍需用同一天的原價屋、PChome、momo 或代理商報價重新確認。PChome 連結若商品下架，仍可用第 10 節的搜尋關鍵字重新查價。

### 7.1 Experiment 入門實驗方案：約 100k TWD

定位：低於 200k 的完整 AI 工作站。目標是把 YOLO、OCR、RAG、小型 LLM、16GB VRAM VLM 測試跑起來，成本控制在約 100k。

| 零件 | 建議品項 | 參考價格 | 價格來源 / 備註 |
|---|---|---:|---|
| GPU | GIGABYTE RTX 5070 Ti WINDFORCE SFF 16G | 33,090 TWD | [PChome DRADL2-A900JNVIV](https://24h.pchome.com.tw/prod/DRADL2-A900JNVIV)；16GB VRAM，NVIDIA 官方 RTX 5070 Ti TGP 300W |
| CPU | AMD Ryzen 9 9900X | 14,450 TWD | [PChome DRAI7E-A900HP67L](https://24h.pchome.com.tw/prod/DRAI7E-A900HP67L) |
| Motherboard | MSI PRO B850-P WIFI | 5,790 TWD | [PChome DSAJ9P-A900J04ZK](https://24h.pchome.com.tw/prod/DSAJ9P-A900J04ZK) |
| RAM | Crucial DDR5 64GB | 24,989 TWD | [PChome DRACFY-A900J98EO](https://24h.pchome.com.tw/prod/DRACFY-A900J98EO)；2026 記憶體價格偏高，採購前需重查 |
| SSD | Crucial T500 2TB NVMe | 11,800 TWD | [PChome DSBC7E-A900H35MY](https://24h.pchome.com.tw/prod/DSBC7E-A900H35MY) |
| PSU | Corsair RM1000e 1000W Gold ATX 3.1 | 4,990 TWD | [PChome DSAZ1J-A900ICIM8](https://24h.pchome.com.tw/prod/DSAZ1J-A900ICIM8)；保留未來 GPU 升級空間 |
| Cooling | Noctua NH-D15 | 3,615 TWD | [PChome DSBC1T-A900GC4AI](https://24h.pchome.com.tw/prod/DSBC1T-A900GC4AI) |
| Case | Fractal Meshify 3 RGB E-ATX | 6,190 TWD | [PChome DRAEB3-A900IS72E](https://24h.pchome.com.tw/prod/DRAEB3-A900IS72E) |
| Assembly / fans / cables | 組裝、額外風扇、線材、Ubuntu 安裝預留 | 3,000 TWD | 規劃預留；實際依採購商報價 |
| **合計** |  | **約 107,914 TWD** | 目標帶：約 106k-110k TWD |

可以做：

- 目前 YOLO26n / YOLOv8n 訓練與驗證。
- OCR pipeline、embedding + RAG、LLM 報告 demo。
- Qwen2.5-VL-3B 與部分 7B quantized VLM 圖片測試。
- 一個固定 VLM/LLM 推論服務，或一個 training job。

不適合：

- 兩人同時跑重 GPU job。
- 長影片大量 frame 直接丟 VLM。
- 7B VLM 高解析度、多圖、長 context 穩定服務。

結論：Experiment 是成本敏感但可用的 AI 工作站，不是玩具等級。它適合先證明 OCR + RAG + LLM + VLM feedback pipeline 的價值。

### 7.2 Mid 實驗到部署方案：約 200k TWD

定位：本報告主建議。目標是在 200k 左右提供兩人共享、雙 GPU 並行、Docker 化部署與 report system demo/內部服務能力。

| 零件 | 建議品項 | 參考價格 | 價格來源 / 備註 |
|---|---|---:|---|
| GPU 1 | MSI GeForce RTX 5080 16G VENTUS 3X OC | 44,990 TWD | [PChome DRADLA-1900JT9XO](https://24h.pchome.com.tw/prod/DRADLA-1900JT9XO)；NVIDIA 官方 RTX 5080 為 16GB GDDR7、TGP 360W |
| GPU 2 | GIGABYTE RTX 5070 Ti WINDFORCE SFF 16G | 33,090 TWD | [PChome DRADL2-A900JNVIV](https://24h.pchome.com.tw/prod/DRADL2-A900JNVIV)；第二張卡給另一位使用者或固定推論服務 |
| CPU | AMD Ryzen 9 9950X | 20,150 TWD | [PChome DSBC0B-A900IFUT2](https://24h.pchome.com.tw/prod/DSBC0B-A900IFUT2) |
| Motherboard | GIGABYTE X870E AORUS PRO | 11,990 TWD | [PChome DSAJ9P-A900HYULK](https://24h.pchome.com.tw/prod/DSAJ9P-A900HYULK)；需採購前確認雙 GPU 實體間距與 PCIe 配置 |
| RAM | Crucial DDR5 128GB | 50,999 TWD | [PChome DRACFY-A900JNWYF](https://24h.pchome.com.tw/prod/DRACFY-A900JNWYF)；多 container、RAG、資料處理較穩 |
| SSD | Crucial T500 2TB NVMe | 11,800 TWD | [PChome DSBC7E-A900H35MY](https://24h.pchome.com.tw/prod/DSBC7E-A900H35MY)；若影片資料變大，可加 4TB 資料碟 |
| PSU | Seasonic VERTEX GX 1200W Gold ATX 3.1 | 6,490 TWD | [PChome DSAZ1I-A900JE12Y](https://24h.pchome.com.tw/prod/DSAZ1I-A900JE12Y)；雙 GPU 建議 1200W 起 |
| Cooling | ARCTIC Liquid Freezer III Pro 420 | 4,510 TWD | [PChome DRAE4B-A900J8X3A](https://24h.pchome.com.tw/prod/DRAE4B-A900J8X3A) |
| Case | Fractal Meshify 3 XL E-ATX | 9,790 TWD | [PChome DRAEB3-A900IS7A7](https://24h.pchome.com.tw/prod/DRAEB3-A900IS7A7)；雙 GPU 需要空間與風道 |
| Assembly / fans / cables | 組裝、風扇、支架、線材、Ubuntu 安裝預留 | 3,000 TWD | 規劃預留；雙 GPU 裝機前需確認顯卡厚度 |
| **合計** |  | **約 198,809 TWD** | 目標帶：約 195k-205k TWD |

可以做：

- YOLO 訓練與部署。
- OCR + RAG + LLM 報告服務。
- 影片切幀後，對 keyframe 做 VLM 分析。
- 兩位使用者同時 access：一張 GPU 跑 training，另一張 GPU 跑 inference/service。
- 固定 VLM/LLM container，避免每個人重複載入模型浪費 VRAM。

仍需注意：

- 雙 GPU 代表 concurrency 變好，不代表單一模型 VRAM 變成 32GB；一般情況每個 job 仍受單張 16GB VRAM 限制。
- 若要穩定跑高解析度 7B VLM、14B VLM 或長 context，需要量化、降解析度、batch 控制，或改 Expert / cloud。
- 雙 GPU 消費卡長時間滿載要注意機殼風道、辦公室溫度與噪音。

結論：Mid 最符合「公司真的要把 OCR + RAG + LLM + video frame feedback 做到部署」的需求，也是最適合拿給主管選的主方案。

### 7.3 Expert 研發投入方案：200k+，示範約 420k 起

定位：公司確認 AI 是核心研發方向，不希望一年內被 16GB VRAM 卡住。此方案把目標放在 32GB VRAM、較完整的本地 VLM/LLM 服務、穩定資料處理與 UPS。

| 零件 | 建議品項 | 參考價格 | 價格來源 / 備註 |
|---|---|---:|---|
| GPU | RTX 5090 32GB 等級 | 229,990 TWD | [PChome RTX 5090 bundle example](https://24h.pchome.com.tw/prod/DRADUX-A900K6E7Y)；台灣 5090 價格常有 bundle 或高溢價，需向通路確認單卡報價 |
| CPU | AMD Ryzen 9 9950X3D | 24,150 TWD | [PChome DRAI7H-1900JWR1T](https://24h.pchome.com.tw/prod/DRAI7H-1900JWR1T) |
| Motherboard | ASUS ROG CROSSHAIR X870E HERO 等級 | 20,990 TWD | [PChome ASUS X870E search](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=ASUS%20X870E&page=1&sort=sale/dc)；採購時需確認 PCIe slot、BIOS、散熱 |
| RAM | Crucial DDR5 128GB | 50,999 TWD | [PChome DRACFY-A900JNWYF](https://24h.pchome.com.tw/prod/DRACFY-A900JNWYF) |
| SSD 1 | Samsung 990 PRO 4TB | 26,499 TWD | [PChome Samsung 990 PRO 4TB search](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=Samsung%20990%20PRO%204TB&page=1&sort=sale/dc) |
| SSD 2 | Crucial P310 4TB data/cache disk | 15,769 TWD | [PChome DRAHC0-A900IV697](https://24h.pchome.com.tw/prod/DRAHC0-A900IV697) |
| PSU | Corsair HX1200i 1200W Platinum | 9,590 TWD | [PChome DSBE20-A900K1LWG](https://24h.pchome.com.tw/prod/DSBE20-A900K1LWG)；若未來加第二張高階卡，需改 1600W 等級 |
| Cooling | ARCTIC Liquid Freezer III Pro 420 | 4,510 TWD | [PChome DRAE4B-A900J8X3A](https://24h.pchome.com.tw/prod/DRAE4B-A900J8X3A) |
| Case | Fractal Meshify 3 XL E-ATX | 9,790 TWD | [PChome DRAEB3-A900IS7A7](https://24h.pchome.com.tw/prod/DRAEB3-A900IS7A7) |
| UPS | APC Smart-UPS 1500VA 等級 | 20,580 TWD | [PChome DCAR1C-A900FPTXT](https://24h.pchome.com.tw/prod/DCAR1C-A900FPTXT)；保護長時間訓練與資料寫入 |
| Assembly / network / fans | 10GbE、風扇、支架、線材、組裝、Ubuntu 安裝預留 | 10,000 TWD | 規劃預留；實際依採購商報價 |
| **合計** |  | **約 422,867 TWD** | 200k+ 策略投資方案 |

可以做：

- 較穩定的 7B/14B LLM/VLM 本地推論。
- 較長 context 的 RAG 與本地報告服務。
- 大量 video keyframe 批次分析。
- 多使用者共享，並保留較高 VRAM 給重模型。
- 未來 LoRA、較大 batch YOLO 訓練、模型評估與部署壓測。

仍需注意：

- RTX 5090 雖有 32GB VRAM，但 32B/72B VLM 仍可能需要多 GPU、量化或 cloud。
- 5090 功耗高，NVIDIA 官方 TGP 575W、建議系統電源 1000W；辦公室電力、散熱、噪音要評估。
- 消費卡不等於企業級服務卡。若公司要 24/7 正式服務、ECC VRAM、企業保固，需改看 RTX PRO / workstation GPU，預算可能 600k TWD 以上。

結論：Expert 是策略投資，不是 200k 內的採購案。它適合主管已決定公司要把 AI 研發與應用當成長期核心能力時採用。

---

## 8. 邊緣裝置方案

### 8.1 40,000 TWD 內：通用 Edge Gateway

定位：robot arm 旁邊的 camera/control/AI gateway。它要能在網路不穩時保留資料、做簡單判斷，並在可連線時把重模型任務送到主 server。

| 零件 | 建議品項 | 參考價格 | 價格來源 / 備註 |
|---|---|---:|---|
| Edge compute | 現有控制電腦或 x86 industrial mini PC | 10,000-20,000 TWD | 依 I/O、網路、耐溫與現場防護需求詢價 |
| Storage | 1TB NVMe SSD | 5,000 TWD | [PChome 1TB NVMe search](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=1TB%20NVMe&page=1&sort=sale/dc)；用於 frame buffer、log、local cache |
| Camera | 500 萬畫素 PoE IP Camera | 2,080 TWD | [PChome DCAS4L-A900JB4F9](https://24h.pchome.com.tw/prod/DCAS4L-A900JB4F9)；鏡頭焦段需依現場距離確認 |
| Network | PoE switch、網路線、轉接頭 | 3,000 TWD | [PChome PoE switch search](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=PoE%20switch&page=1&sort=sale/dc)；依攝影機數量調整 |
| Industrial mounting | 機櫃固定、DIN rail、保護殼、線材整理 | 5,000 TWD | 規劃預留；現場環境若有粉塵、震動、油污需提高 |
| Power backup | 小型 UPS / DC UPS / 穩壓供電 | 8,000-10,000 TWD | [PChome UPS search](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=UPS&page=1&sort=sale/dc)；若現場已有 UPS 可降成本 |
| Integration reserve | Docker/Linux 安裝、I/O 測試、固定架、備品 | 4,000 TWD | 規劃預留 |
| **合計** |  | **約 37,000-39,000 TWD** | 符合 40k edge 預算，保留少量價格波動空間 |

可做：

- Camera capture 與 frame buffer。
- Robot arm status / PLC / serial / Modbus / API 狀態收集。
- 本地事件 log、斷線快取、恢復後補傳。
- 輕量 YOLO / OCR / OpenCV 規則。
- 小型量化模型的本地 fallback 推論。
- 網路穩定時送主 server 做 VLM/LLM 報告分析。

不建議承諾：

- 本地穩定跑 7B VLM 長 context。
- 本地長影片 VLM 分析。
- 本地完整 RAG + LLM 報告服務。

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
  - Experiment 方案：人工約定時段。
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

### 10.1 台灣採購來源與查價原則

由於 GPU、RAM、SSD 價格波動大，採購前需在同一天確認。主管決策可用本報告的 BOM 做預算方向，但正式採購應以當日報價單為準。

建議採購查價來源：

- [原價屋線上估價](https://www.coolpc.com.tw/evaluate.php)
- [PChome RTX 5070 Ti 查價](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=RTX%205070%20Ti&page=1&sort=sale/dc)
- [PChome RTX 5080 查價](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=RTX%205080&page=1&sort=sale/dc)
- [PChome RTX 5090 查價](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=RTX%205090&page=1&sort=sale/dc)
- [momo RTX 5070 Ti 查價](https://www.momoshop.com.tw/search/searchShop.jsp?keyword=RTX%205070%20Ti)
- [NVIDIA Marketplace / buying options](https://marketplace.nvidia.com/)

本次報告把每個零件列出參考價，但不把台灣零售價格視為最終報價，原因是 2026 年 GPU 與 RAM/VRAM 價格波動明顯，且不同品牌顯卡價格差異很大。

### 10.2 本次價格證據表

| 類別 | 查到的參考品項 | 參考價格 | 來源 | 用在哪個方案 |
|---|---|---:|---|---|
| GPU | RTX 5070 Ti 16GB | 33,090 TWD | [PChome RTX 5070 Ti search](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=RTX%205070%20Ti&page=1&sort=sale/dc) | Experiment / Mid 第二張 GPU |
| GPU | RTX 5080 16GB | 44,990 TWD | [PChome RTX 5080 search](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=RTX%205080&page=1&sort=sale/dc) | Mid 主 GPU |
| GPU | RTX 5090 32GB | 229,990 TWD | [PChome RTX 5090 search](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=RTX%205090&page=1&sort=sale/dc) | Expert |
| CPU | Ryzen 9 9900X | 14,450 TWD | [PChome Ryzen 9 9900X search](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=Ryzen%209%209900X&page=1&sort=sale/dc) | Experiment |
| CPU | Ryzen 9 9950X | 20,150 TWD | [PChome Ryzen 9 9950X search](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=Ryzen%209%209950X&page=1&sort=sale/dc) | Mid |
| CPU | Ryzen 9 9950X3D | 24,150 TWD | [PChome Ryzen 9 9950X3D search](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=Ryzen%209%209950X3D&page=1&sort=sale/dc) | Expert |
| RAM | DDR5 64GB | 24,989 TWD | [PChome Crucial DDR5 64GB search](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=Crucial%20DDR5%2064GB&page=1&sort=sale/dc) | Experiment |
| RAM | DDR5 128GB | 50,999 TWD | [PChome Crucial DDR5 128GB search](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=Crucial%20DDR5%20128GB&page=1&sort=sale/dc) | Mid / Expert |
| Storage | 2TB NVMe SSD | 11,800 TWD | [PChome Crucial T500 2TB search](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=Crucial%20T500%202TB&page=1&sort=sale/dc) | Experiment / Mid |
| Storage | 4TB NVMe SSD | 15,769-26,499 TWD | [PChome 4TB NVMe search](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=4TB%20M.2%20SSD&page=1&sort=sale/dc) | Expert / optional data disk |
| PSU | 1000W Gold | 4,990 TWD | [PChome 1000W Gold PSU search](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=1000W%20Gold%20PSU&page=1&sort=sale/dc) | Experiment |
| PSU | 1200W Gold/Platinum | 6,490-9,590 TWD | [PChome 1200W PSU search](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=1200W%20PSU&page=1&sort=sale/dc) | Mid / Expert |
| Edge compute | x86 industrial mini PC | 10,000-20,000 TWD planning | 依現場 I/O 與防護需求詢價 | Edge |
| Camera | PoE IP camera | 2,080 TWD | [PChome PoE camera example](https://24h.pchome.com.tw/prod/DCAS4L-A900JB4F9) | Edge |

### 10.3 國際價格與市場觀察

RTX 5090 國際市場仍有很大的溢價與供貨差異。PC Gamer 的 GPU price watch 持續追蹤高階卡價格，近期 TechRadar 的 ASUS ProArt RTX 5090 review 也列出該卡價格約 4,099 USD。這說明 Expert 方案的 GPU 成本必須以台灣當日報價為準，不能只看 NVIDIA MSRP。

參考：

- [PC Gamer GPU price watch, July 2026](https://www.pcgamer.com/hardware/graphics-cards/graphics-card-price-watch-deals/)
- [TechRadar ASUS ProArt RTX 5090 review](https://www.techradar.com/computing/gpu/asus-proart-geforce-rtx-5090-review-a-slimmer-sff-ready-rtx-5090-for-creators-who-need-flagship-performance-and-32gb-of-vram)

---

## 11. 風險與決策表

| 風險 | Experiment | Mid | Expert |
|---|---|---|---|
| 對應預算 | 約 100k | 約 200k | 200k+，示範約 420k |
| 超出目標預算 | 低到中，受 RAM/GPU 價格影響 | 中，需壓在 200k 內需要重查價 | 必然超過 200k |
| YOLO 訓練 | 可行 | 可行且較快 | 可行且有餘裕 |
| OCR + RAG + LLM | 可行，但小模型優先 | 可行 | 可行且較穩 |
| 7B VLM | 可實驗，需量化/降解析 | 可實驗到初步部署，但單卡仍 16GB | 較穩，32GB VRAM 餘裕更好 |
| 長影片 VLM | 不建議 | 需切幀與篩選 | 可做更多批次 |
| 兩人同時 GPU job | 可 access，但重 job 需排程 | 較可行，雙 GPU 可分工 | 較可行，但仍需 queue 避免搶資源 |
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
- 若需求確認，再升級為有 GPU 的 x86 edge computer，或將推論固定送到主 server。

---

## 13. 主管決策建議

本報告保持三方案中立，但技術結論如下：

- 若公司只想控制成本、先做 proof of concept：選 Experiment，約 108k TWD。
- 若公司真的想做 OCR + RAG + LLM report system 並走向部署：選 Mid，約 199k TWD，這是本報告主建議。
- 若公司已確定 AI 是未來核心研發方向，且希望本地 32GB VRAM：選 Expert，約 423k TWD 起。

目前更新後的 200k TWD 主 server 預算可以支援 Mid 方案。Mid 的重點不是單張 GPU 跑最大模型，而是用雙 GPU 讓「訓練、推論、服務、兩人使用」可以比較務實地分工。若主管希望單一 VLM/LLM job 有更大 VRAM 餘裕，則要上 Expert 或保留 cloud GPU 作為大型模型短期測試備援。

Edge 40k TWD 預算可以使用現有控制電腦或 x86 industrial mini PC 建置 gateway。它適合 robot arm 現場的 camera capture、狀態收集、斷線快取與輕量 YOLO/OCR；大型 VLM/LLM 報告仍應由主 server 負責。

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
10. Edge gateway 方案。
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
| RTX 5060 Ti official specs | [NVIDIA RTX 5060 Family](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/) |
| RTX 5070 Ti official specs | [NVIDIA RTX 5070 Family](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5070-family/) |
| RTX 5080 official specs | [NVIDIA RTX 5080](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5080/) |
| RTX 4090 official specs | [NVIDIA RTX 4090](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/) |
| RTX 5090 official specs | [NVIDIA RTX 5090](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/) |
| GPU market price watch | [PC Gamer GPU price watch](https://www.pcgamer.com/hardware/graphics-cards/graphics-card-price-watch-deals/) |
| RTX 5090 market price example | [TechRadar ASUS ProArt RTX 5090 review](https://www.techradar.com/computing/gpu/asus-proart-geforce-rtx-5090-review-a-slimmer-sff-ready-rtx-5090-for-creators-who-need-flagship-performance-and-32gb-of-vram) |
| 台灣 GPU 查價 | [PChome RTX 5070 Ti](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=RTX%205070%20Ti&page=1&sort=sale/dc), [PChome RTX 5080](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=RTX%205080&page=1&sort=sale/dc), [PChome RTX 5090](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=RTX%205090&page=1&sort=sale/dc) |
| 台灣整機零件查價 | [原價屋線上估價](https://www.coolpc.com.tw/evaluate.php), [PChome 搜尋 API](https://ecshweb.pchome.com.tw/search/v4.3/all/results?q=Ryzen%209%209950X&page=1&sort=sale/dc), [momo 搜尋](https://www.momoshop.com.tw/search/searchShop.jsp?keyword=RTX%205070%20Ti) |
