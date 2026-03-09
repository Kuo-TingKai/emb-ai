# 嵌入式 AI 範例系統專案 (Embedded AI Example)

根據 JD「深度學習影像辨識、模型加速、嵌入式實現、系統整合測試」整理的完整範例：從 Python 訓練/推論、ONNX 導出、C++ 演算法移植到多執行緒推論與單元測試。

## 專案結構

```
emb-ai/
├── emb-ai.md          # 需求與技術說明
├── requirements.txt   # Python 依賴
├── python/            # 1. 影像辨識應用 + 2. 模型導出
│   ├── inference_resnet.py   # ResNet 預處理與推論
│   └── export_onnx.py       # 導出 ONNX (TensorRT/OpenVINO 用)
├── cpp/                # 3. 嵌入式實現 + 4. 系統整合
│   ├── CMakeLists.txt
│   ├── include/
│   │   ├── preprocess.hpp      # 影像預處理 (HWC→CHW, 正規化)
│   │   ├── inference_pipeline.hpp  # 多執行緒推論佇列
│   │   └── simple_conv.hpp    # 演算法移植範例 (卷積概念)
│   ├── src/
│   │   ├── preprocess.cpp
│   │   ├── inference_pipeline.cpp
│   │   ├── simple_conv.cpp
│   │   └── main.cpp           # 主程式示範
│   └── tests/                 # gtest 單元測試 + Mock 加速器
│       ├── test_preprocess.cpp
│       ├── test_mock_inference.cpp
│       └── test_simple_conv.cpp
├── models/             # 導出後的 ONNX 模型 (執行 export 後產生)
└── scripts/            # 模擬/測試腳本
```

## 環境需求

- **Python**: 3.8+，PyTorch、torchvision、OpenCV、Pillow、ONNX
- **C++**: C++14、CMake 3.14+、OpenCV、GTest（選用，用於單元測試）

**安裝 C++ 依賴範例：**

- **macOS**: `brew install opencv`；GTest: `brew install googletest` 後在 CMake 中設定 `GTEST_ROOT`
- **Ubuntu/Debian**: `sudo apt-get install build-essential cmake libopencv-dev libgtest-dev`

## 快速開始

### 1. Python：影像辨識與 ONNX 導出

```bash
# 建立虛擬環境並安裝依賴（專案內已含經典 CV 測試圖 data/lena.jpg）
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 使用經典測試圖 Lena 做 ResNet 推論
python python/inference_resnet.py data/lena.jpg

# 導出 ResNet 為 ONNX（供 TensorRT / OpenVINO 使用）
python python/export_onnx.py
# 輸出: models/resnet18.onnx
```

### 2. C++：編譯與執行

```bash
cd cpp
mkdir build && cd build
cmake ..
cmake --build .

# 執行主程式（多執行緒推論佇列示範）
./emb_ai_main

# 執行單元測試（需已安裝 GTest）
ctest
# 或直接執行
./emb_ai_tests
```

### 3. 模擬器/加速器測試（依文件建議）

- **TensorRT 模擬**（PC 上測延遲，無需 Jetson）：
  ```bash
  trtexec --onnx=models/resnet18.onnx --fp16 --avgRuns=100
  ```
- **架構模擬**：使用 Docker + QEMU 跑 ARM 環境，驗證 cross-compile 與數值一致性。
- **資源限制**：例如 `docker run -m 512m ...` 模擬嵌入式記憶體限制。

## 對應 JD 四項能力

| 項目 | 本專案對應 |
|------|------------|
| 1. 深度學習影像辨識之應用開發 | `python/inference_resnet.py`：預處理、載入模型、推論 |
| 2. 模型、加速器系統開發 | `python/export_onnx.py` → ONNX；C++ 端可接 TensorRT/SNPE |
| 3. 嵌入式系統實現(演算法移植) | `cpp`: preprocess (OpenCV)、HWC→CHW、`simple_conv` 演算法移植 |
| 4. 系統整合測試 | `cpp`: 多執行緒 pipeline、gtest 單元測試、Mock 加速器 |

## 面試關鍵字（來自 emb-ai.md）

- **程式語言**: C++11/14, Python (NumPy, OpenCV)
- **AI 部署**: ONNX, TensorRT, Quantization (INT8/FP16)
- **嵌入式**: CMake, Cross-compilation, Makefile, GDB
- **系統**: std::thread, Memory Management (e.g. unique_ptr)

## 授權與備註

本專案為範例與學習用。實際產品需替換 `IAccelerator` 為真實 NPU/GPU 介面，並依目標板進行 cross-compilation 與實機測試。
