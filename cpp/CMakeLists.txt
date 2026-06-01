cmake_minimum_required(VERSION 3.16)
project(hand_bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)

# Qt5 or Qt6 — Core for JSON, Gui for QImage/QPainter/QFont.
find_package(QT NAMES Qt6 Qt5 REQUIRED COMPONENTS Core Gui)
find_package(Qt${QT_VERSION_MAJOR} REQUIRED COMPONENTS Core Gui)
find_package(OpenCV REQUIRED)

# ── Reusable bridge library (link this into your Qt app) ────────────────────
add_library(hand_bridge STATIC
    hand_client.cpp
    hand_visualizer.cpp
)
target_include_directories(hand_bridge PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(hand_bridge PUBLIC
    Qt${QT_VERSION_MAJOR}::Core
    Qt${QT_VERSION_MAJOR}::Gui
    ${OpenCV_LIBS}
)
target_include_directories(hand_bridge PUBLIC ${OpenCV_INCLUDE_DIRS})
# POSIX shared memory + semaphores need librt / libpthread on Linux.
# Windows uses CreateFileMapping/CreateSemaphore from kernel32 (always linked).
if(UNIX)
    target_link_libraries(hand_bridge PUBLIC rt pthread)
endif()

# ── Demo executable ─────────────────────────────────────────────────────────
add_executable(hand_example example_main.cpp)
target_link_libraries(hand_example PRIVATE hand_bridge)
