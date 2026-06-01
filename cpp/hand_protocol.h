// Shared-memory IPC protocol — C++ mirror of bridge/protocol.py.
// Any change here MUST be mirrored in bridge/protocol.py and vice-versa.
#pragma once

#include <cstdint>
#include <cstddef>

namespace handbridge {

// Object names. POSIX requires a leading '/'; Windows kernel object names must
// NOT have one. Mirror of the platform branch in bridge/protocol.py.
#ifdef _WIN32
constexpr const char* FRAME_SHM_NAME  = "hand_frame";
constexpr const char* RESULT_SHM_NAME = "hand_result";
constexpr const char* SEM_FRAME_READY  = "hand_frame_ready";
constexpr const char* SEM_RESULT_READY = "hand_result_ready";
#else
constexpr const char* FRAME_SHM_NAME  = "/hand_frame";
constexpr const char* RESULT_SHM_NAME = "/hand_result";
constexpr const char* SEM_FRAME_READY  = "/hand_frame_ready";
constexpr const char* SEM_RESULT_READY = "/hand_result_ready";
#endif

constexpr std::uint32_t MAGIC = 0x444E4148u;  // 'HAND' little-endian

// Frame shared-memory header. Raw BGR pixels start at FRAME_DATA_OFFSET.
//   offset 0  : uint32 magic
//   offset 4  : uint32 frame_id
//   offset 8  : int32  width
//   offset 12 : int32  height
//   offset 16 : int32  channels
#pragma pack(push, 1)
struct FrameHeader {
    std::uint32_t magic;
    std::uint32_t frame_id;
    std::int32_t  width;
    std::int32_t  height;
    std::int32_t  channels;
};
#pragma pack(pop)

constexpr std::size_t FRAME_DATA_OFFSET = 64;  // pixels begin here

constexpr std::int32_t MAX_WIDTH  = 1920;
constexpr std::int32_t MAX_HEIGHT = 1080;
constexpr std::int32_t CHANNELS   = 3;
constexpr std::size_t  FRAME_SHM_SIZE =
    FRAME_DATA_OFFSET + static_cast<std::size_t>(MAX_WIDTH) * MAX_HEIGHT * CHANNELS;

constexpr std::size_t RESULT_SHM_SIZE   = 256 * 1024;  // 256 KB
constexpr std::size_t RESULT_DATA_OFFSET = 4;           // uint32 length prefix

}  // namespace handbridge
