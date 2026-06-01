# C++/Qt ↔ Python 手部检测 集成指南

本文档说明 C++/Qt 界面如何调用本 Python 项目、双方的通信机制，以及如何部署运行。

---

## 1. 总体架构

```
┌─────────────────────────────┐         共享内存 + 命名信号量        ┌──────────────────────────────┐
│  C++ / Qt 进程               │ ───────────────────────────────────▶ │  Python 服务进程              │
│                             │                                       │  (bridge/shm_server.py)      │
│  • 从相机读帧 (cv::Mat BGR)  │   /hand_frame   ← 写入整帧图像        │  • MediaPipe / RTMPose 推理   │
│  • HandClient.process()     │   /hand_frame_ready (信号量)          │  • GestureRecognizer 动作识别 │
│  • HandVisualizer.draw()    │                                       │  • 回写关键点+动作 (JSON)     │
│  • 显示最终结果              │   /hand_result  → 读取结果(JSON)      │                              │
│                             │ ◀─────────────────────────────────── │                              │
└─────────────────────────────┘   /hand_result_ready (信号量)         └──────────────────────────────┘
```

**关键设计**：只有「输入图像」是大数据（C++ → Python，约 1~6 MB/帧）；返回的关键点+动作只有几百字节。
C++ 端本来就持有原始帧，所以 **Python 不回传图像**，C++ 在自己的帧上调用 `HandVisualizer` 绘制。
图像通过共享内存零额外拷贝传递，整帧只做一次 `memcpy`（<1 ms），实时性损耗可忽略。

---

## 2. 通信机制（共享内存 + 信号量握手）

采用 POSIX 共享内存 + POSIX 命名信号量，Python 与 C++ 都能直接使用，无需序列化大数据。

| 对象 | 名称 | 用途 |
|---|---|---|
| 共享内存 | `/hand_frame`  | C++ 写入一帧 BGR 图像（头部 + 像素）|
| 共享内存 | `/hand_result` | Python 写入结果 JSON（长度前缀 + UTF-8）|
| 信号量   | `/hand_frame_ready`  | C++ post → Python wait |
| 信号量   | `/hand_result_ready` | Python post → C++ wait |

**单帧在途的请求/响应握手**（每帧严格一来一回，天然无锁、无竞态）：

```
C++ (生产者)                              Python (消费者)
─────────────                            ───────────────
把帧写入 /hand_frame
sem_post(frame_ready)   ───────────────▶ sem_wait(frame_ready)
sem_wait(result_ready)                   推理 + 动作识别
                                         把 JSON 写入 /hand_result
                        ◀─────────────── sem_post(result_ready)
读取 /hand_result
```

布局常量是 **唯一真源**，C++ 与 Python 两侧必须一致：
- Python：`bridge/protocol.py`
- C++：`cpp/hand_protocol.h`
（改一处必须同步改另一处。）

返回的 JSON 结构：

```json
{
  "frame_id": 123,
  "fps": 28.5,                       // 服务端推理帧率（参考用）
  "model": "MediaPipe Hands (GPU)",
  "hands": [
    {
      "handedness": "Right",
      "gesture": "抓握 Grasp",         // 显示字符串，Unknown 时为空串
      "keypoints": [[x, y], ...],     // 21 个点，原图像素坐标
      "scores":    [s, ...]           // 21 个置信度 [0,1]
    }
  ]
}
```

---

## 3. C++ 侧如何调用（三步）

```cpp
#include "hand_client.h"
#include "hand_visualizer.h"

handbridge::HandClient client;
client.connect();                         // 打开共享内存/信号量，自动重试直到服务就绪
                                          // 返回 false 时查看 client.lastError()

handbridge::HandVisualizer viz;
viz.setFontFamily("Noto Sans CJK SC");    // 中文动作文字字体（任意含 CJK 的字体）

cv::Mat frame;                            // 来自相机：CV_8UC3 BGR
handbridge::HandResult result;

while (capture.read(frame)) {
    client.process(frame, result);        // 发一帧，阻塞等关键点+动作返回

    QImage canvas = handbridge::matToQImage(frame);  // 自带 BGR→RGB 转换
    viz.draw(canvas, result, myFps);       // 在原帧上画骨架/关键点/中文动作/FPS/模型名
    // 把 canvas 显示到 QLabel / QWidget / QML VideoOutput ...
}

client.disconnect();
```

- **你不需要指定模型**：服务进程默认 `mediapipe / gpu`（在 `shm_server.py` 启动参数里设定）。
- **必须是长连接**：`connect()` 一次、循环 `process()`、退出时 `disconnect()`。
  因为 MediaPipe 用 VIDEO 模式做时序跟踪、动作识别需要跨帧历史，所以服务进程是有状态的，
  不能每帧重连。
- `result.fps` 是服务端推理帧率；界面上显示的端到端 FPS 建议你在 C++ 侧自测（见 `example_main.cpp`）。

---

## 4. 如何部署 / 启动顺序

1. **Python 服务进程**（先启动，或由 Qt 用 `QProcess` 拉起）：
   ```bash
   conda activate torch2.4_cuda12.1
   cd /path/to/hand_python
   python -m bridge.shm_server                       # 默认 mediapipe / gpu
   # 或： python -m bridge.shm_server --model rtmpose --device cpu
   ```
   首次启动会加载模型（数秒）。`HandClient::connect()` 会自动重试等待，无需手动同步。

2. **C++ 程序**：用 `cpp/CMakeLists.txt` 构建：
   ```bash
   cd cpp && mkdir build && cd build
   cmake .. && make
   ./hand_example            # 相机 0
   ./hand_example video.mp4  # 视频文件
   ```
   把 `hand_bridge` 静态库链接进你的 Qt 工程即可（依赖 Qt Core/Gui + OpenCV + librt/pthread）。

### 用 QProcess 自动管理 Python 服务（推荐做法）
```cpp
auto* py = new QProcess(this);
py->setProgram("/home/linux/anaconda3/envs/torch2.4_cuda12.1/bin/python");
py->setArguments({"-m", "bridge.shm_server"});
py->setWorkingDirectory("/path/to/hand_python");
py->start();
// 然后 client.connect() —— 会自动等服务把模型加载完
// 程序退出时： py->terminate();  （服务收到 SIGTERM 会清理共享内存/信号量）
```

---

## 5. 依赖

- **Python**：
  - Linux/macOS：`pip install posix-ipc`（已按平台条件加入 `requirements.txt`）。
  - Windows：**无需额外依赖**，用标准库 `mmap`(tagname) + `ctypes` 调 kernel32。
  - 其余（mediapipe / opencv 等）两平台相同。
- **C++**：Qt5 或 Qt6（Core, Gui）、OpenCV4。
  - Linux：POSIX 共享内存/信号量，链接 `-lrt -lpthread`（CMake 已自动按 `if(UNIX)` 处理）。
  - Windows：用 `CreateFileMapping`/`CreateSemaphore`（kernel32，默认链接），无需额外库。

---

## 5b. Windows 与 Linux 的差异（同一套代码已兼容两端）

业务逻辑与绘制**完全跨平台**，只有「共享内存 + 信号量」这层 OS 原语不同，已分别封装：

| 层 | Linux | Windows | 封装位置 |
|---|---|---|---|
| Python IPC | `posix_ipc`（`shm_open`/`sem_open`）| stdlib `mmap(tagname)` + `ctypes`→kernel32 | `bridge/ipc.py`（按平台自动切换）|
| C++ IPC | `<sys/mman.h>` / `<semaphore.h>` | `CreateFileMapping` / `CreateSemaphore` | `cpp/hand_client.cpp`（`#ifdef _WIN32` 分支）|
| 对象命名 | 需带前导 `/`（如 `/hand_frame`）| **不能**带 `/`（如 `hand_frame`）| `protocol.py` / `hand_protocol.h` 按平台选择 |

完全不变的文件（两端共用）：`hand_session.py`、`hand_visualizer.{h,cpp}`、JSON 结果结构、握手时序。

**Windows 注意事项**：
- Python 服务进程与 C++ 程序需运行在**同一个 Windows 登录会话**下（命名内核对象默认在会话命名空间）。
  用 `QProcess` 由 Qt 程序拉起 Python 即满足此条件。
- Windows 上内核对象在最后一个句柄关闭时自动销毁，**无需手动清理**（不像 POSIX 共享内存会残留）。
- conda 环境照常：`conda activate <env> && python -m bridge.shm_server`（PowerShell 同理）。
- C++ 用 MSVC 构建时，CMake 的 `find_package(Qt..)` 与 `find_package(OpenCV)` 需指向 Windows 上安装的 Qt / OpenCV（设置 `CMAKE_PREFIX_PATH`）。

---

## 6. 文件清单

| 文件 | 作用 |
|---|---|
| `bridge/protocol.py`     | 协议常量/布局（Python 真源）|
| `bridge/hand_session.py` | 有状态会话：检测 + 动作识别封装（可单独 import 调用）|
| `bridge/shm_server.py`   | 共享内存服务进程入口 |
| `bridge/_smoke_test.py`  | 纯 Python 模拟 C++ 客户端，验证协议（无需编译 C++）|
| `cpp/hand_protocol.h`    | 协议常量（C++ 真源，须与 protocol.py 一致）|
| `cpp/hand_client.{h,cpp}`| `HandClient`：写帧、握手、解析 JSON 结果 |
| `cpp/hand_visualizer.{h,cpp}` | `HandVisualizer`：QPainter 绘制骨架/关键点/中文动作/FPS/模型名 |
| `cpp/example_main.cpp`   | 端到端示例（相机 → 客户端 → 可视化 → 窗口）|
| `cpp/CMakeLists.txt`     | 构建（Qt5/Qt6 + OpenCV）|
