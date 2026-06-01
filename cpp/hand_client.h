// HandClient — C++/Qt client for the Python shared-memory hand-detection service.
//
// Lifecycle:
//     HandClient client;
//     client.connect();                 // opens shm + semaphores (retries until service is up)
//     HandResult res;
//     client.process(bgrMat, res);      // one frame in → keypoints + gestures out
//     ...
//     client.disconnect();
//
// The client owns NO state on the Python side beyond the frame counter; the
// detector/gesture history lives in the service process.
#pragma once

#include <array>
#include <cstdint>
#include <QPointF>
#include <QString>
#include <QVector>

#include <opencv2/core.hpp>

#include "hand_protocol.h"

namespace handbridge
{

    // One detected hand. keypoints are in ORIGINAL-frame pixel coordinates.
    struct Hand
    {
        std::array<QPointF, 21> keypoints{};
        std::array<float, 21> scores{};
        QString handedness; // "Left" | "Right" | "Unknown"
        QString gesture;    // display string, e.g. "抓握 Grasp"; empty when unknown
    };

    struct HandResult
    {
        std::uint32_t frameId = 0;
        double fps = 0.0; // service-side inference FPS (informational)
        QString model;    // e.g. "MediaPipe Hands (GPU)"
        QVector<Hand> hands;
    };

    class HandClient
    {
    public:
        HandClient() = default;
        ~HandClient();

        HandClient(const HandClient &) = delete;
        HandClient &operator=(const HandClient &) = delete;

        // Open the shared memory + semaphores created by the Python service.
        // Retries opening every 50 ms until timeoutMs elapses (the service may
        // still be loading its model). Returns true on success.
        bool connect(int timeoutMs = 15000);

        // Send one BGR frame (8UC3) and block until the result is ready.
        // Returns false on protocol/timeout error. waitMs <= 0 waits forever.
        bool process(const cv::Mat &bgr, HandResult &out, int waitMs = 5000);

        void disconnect();

        bool isConnected() const { return connected_; }
        QString lastError() const { return lastError_; }

    private:
        bool parseResult(const char *json, int len, HandResult &out);

        void *framePtr_ = nullptr;
        void *resultPtr_ = nullptr;
        void *semFrame_ = nullptr;  // sem_t* (kept opaque to avoid <semaphore.h> in header)
        void *semResult_ = nullptr; // sem_t*
        std::uint32_t frameId_ = 0;
        bool connected_ = false;
        QString lastError_;
    };

} // namespace handbridge
