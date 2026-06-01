#include "hand_client.h"

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <semaphore.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#  include <cerrno>
#  include <ctime>
#endif

#include <cstring>

#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QThread>

namespace handbridge {

// ── OS primitives (the ONLY platform-specific code). nullptr == failure. ────
namespace {

void* osOpenShm(const char* name, std::size_t size) {
#ifdef _WIN32
    HANDLE h = ::OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, name);
    if (!h) return nullptr;
    void* p = ::MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, size);
    ::CloseHandle(h);  // the mapped view stays valid after closing the handle
    return p;
#else
    int fd = ::shm_open(name, O_RDWR, 0666);
    if (fd < 0) return nullptr;
    void* p = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    return (p == MAP_FAILED) ? nullptr : p;
#endif
}

void osCloseShm(void* p, std::size_t size) {
    if (!p) return;
#ifdef _WIN32
    (void)size;
    ::UnmapViewOfFile(p);
#else
    ::munmap(p, size);
#endif
}

void* osOpenSem(const char* name) {
#ifdef _WIN32
    return ::OpenSemaphoreA(SEMAPHORE_ALL_ACCESS, FALSE, name);  // NULL on failure
#else
    sem_t* s = ::sem_open(name, 0);
    return (s == SEM_FAILED) ? nullptr : s;
#endif
}

void osCloseSem(void* s) {
    if (!s) return;
#ifdef _WIN32
    ::CloseHandle(s);
#else
    ::sem_close(static_cast<sem_t*>(s));
#endif
}

bool osSemPost(void* s) {
#ifdef _WIN32
    return ::ReleaseSemaphore(s, 1, nullptr) != 0;
#else
    return ::sem_post(static_cast<sem_t*>(s)) == 0;
#endif
}

bool osSemWait(void* s, int waitMs) {
#ifdef _WIN32
    DWORD ms = (waitMs <= 0) ? INFINITE : static_cast<DWORD>(waitMs);
    return ::WaitForSingleObject(s, ms) == WAIT_OBJECT_0;
#else
    sem_t* sem = static_cast<sem_t*>(s);
    if (waitMs <= 0) {
        int rc;
        while ((rc = ::sem_wait(sem)) != 0 && errno == EINTR) {}
        return rc == 0;
    }
    struct timespec ts{};
    ::clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec  += waitMs / 1000;
    ts.tv_nsec += (waitMs % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) { ts.tv_sec += 1; ts.tv_nsec -= 1000000000L; }
    int rc;
    while ((rc = ::sem_timedwait(sem, &ts)) != 0 && errno == EINTR) {}
    return rc == 0;
#endif
}

}  // namespace

// ── Cross-platform client logic ─────────────────────────────────────────────

HandClient::~HandClient() { disconnect(); }

bool HandClient::connect(int timeoutMs) {
    const int stepMs = 50;
    int waited = 0;
    while (true) {
        framePtr_  = osOpenShm(FRAME_SHM_NAME,  FRAME_SHM_SIZE);
        resultPtr_ = osOpenShm(RESULT_SHM_NAME, RESULT_SHM_SIZE);
        semFrame_  = osOpenSem(SEM_FRAME_READY);
        semResult_ = osOpenSem(SEM_RESULT_READY);

        if (framePtr_ && resultPtr_ && semFrame_ && semResult_) {
            connected_ = true;
            lastError_.clear();
            return true;
        }

        disconnect();  // partial open — clean up before retrying
        if (waited >= timeoutMs) {
            lastError_ = QStringLiteral(
                "timed out connecting to hand service (is `python -m bridge.shm_server` running?)");
            return false;
        }
        QThread::msleep(stepMs);
        waited += stepMs;
    }
}

bool HandClient::process(const cv::Mat& bgr, HandResult& out, int waitMs) {
    if (!connected_) { lastError_ = QStringLiteral("not connected"); return false; }

    if (bgr.type() != CV_8UC3) {
        lastError_ = QStringLiteral("frame must be CV_8UC3 (BGR)");
        return false;
    }
    if (bgr.cols > MAX_WIDTH || bgr.rows > MAX_HEIGHT) {
        lastError_ = QStringLiteral("frame %1x%2 exceeds max %3x%4")
            .arg(bgr.cols).arg(bgr.rows).arg(MAX_WIDTH).arg(MAX_HEIGHT);
        return false;
    }

    // ── Write header + pixels into the frame shared memory ──────────────────
    auto* hdr = reinterpret_cast<FrameHeader*>(framePtr_);
    hdr->magic    = MAGIC;
    hdr->frame_id = ++frameId_;
    hdr->width    = bgr.cols;
    hdr->height   = bgr.rows;
    hdr->channels = CHANNELS;

    auto* dst = static_cast<unsigned char*>(framePtr_) + FRAME_DATA_OFFSET;
    const std::size_t rowBytes = static_cast<std::size_t>(bgr.cols) * CHANNELS;
    if (bgr.isContinuous()) {
        std::memcpy(dst, bgr.data, rowBytes * bgr.rows);
    } else {
        for (int y = 0; y < bgr.rows; ++y)
            std::memcpy(dst + y * rowBytes, bgr.ptr(y), rowBytes);
    }

    // ── Signal frame ready, then wait for the result ───────────────────────
    if (!osSemPost(semFrame_)) {
        lastError_ = QStringLiteral("failed to signal frame-ready semaphore");
        return false;
    }
    if (!osSemWait(semResult_, waitMs)) {
        lastError_ = QStringLiteral("timed out waiting for result (service stalled?)");
        return false;
    }

    // ── Read JSON result ────────────────────────────────────────────────────
    std::uint32_t len = 0;
    std::memcpy(&len, resultPtr_, sizeof(len));
    if (len == 0 || RESULT_DATA_OFFSET + len > RESULT_SHM_SIZE) {
        lastError_ = QStringLiteral("invalid result length %1").arg(len);
        return false;
    }
    const char* json = static_cast<const char*>(resultPtr_) + RESULT_DATA_OFFSET;
    return parseResult(json, static_cast<int>(len), out);
}

bool HandClient::parseResult(const char* json, int len, HandResult& out) {
    QJsonParseError err{};
    const QJsonDocument doc = QJsonDocument::fromJson(QByteArray(json, len), &err);
    if (err.error != QJsonParseError::NoError || !doc.isObject()) {
        lastError_ = QStringLiteral("JSON parse error: %1").arg(err.errorString());
        return false;
    }
    const QJsonObject root = doc.object();

    out = HandResult{};
    out.frameId = static_cast<std::uint32_t>(root.value("frame_id").toDouble());
    out.fps     = root.value("fps").toDouble();
    out.model   = root.value("model").toString();

    for (const QJsonValue& hv : root.value("hands").toArray()) {
        const QJsonObject ho = hv.toObject();
        Hand hand;
        hand.handedness = ho.value("handedness").toString();
        hand.gesture    = ho.value("gesture").toString();

        const QJsonArray kp = ho.value("keypoints").toArray();
        const QJsonArray sc = ho.value("scores").toArray();
        for (int i = 0; i < 21; ++i) {
            if (i < kp.size()) {
                const QJsonArray pt = kp.at(i).toArray();
                hand.keypoints[i] = QPointF(pt.at(0).toDouble(), pt.at(1).toDouble());
            }
            hand.scores[i] = (i < sc.size()) ? static_cast<float>(sc.at(i).toDouble()) : 0.f;
        }
        out.hands.push_back(std::move(hand));
    }
    lastError_.clear();
    return true;
}

void HandClient::disconnect() {
    osCloseShm(framePtr_,  FRAME_SHM_SIZE);  framePtr_  = nullptr;
    osCloseShm(resultPtr_, RESULT_SHM_SIZE); resultPtr_ = nullptr;
    osCloseSem(semFrame_);  semFrame_  = nullptr;
    osCloseSem(semResult_); semResult_ = nullptr;
    connected_ = false;
}

}  // namespace handbridge
