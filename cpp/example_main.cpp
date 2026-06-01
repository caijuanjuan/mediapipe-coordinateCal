// Minimal end-to-end example: camera → HandClient → HandVisualizer → window.
//
// Build it with the provided CMakeLists.txt, then:
//     1. start the Python service:  python -m bridge.shm_server
//     2. run this:                  ./hand_example            (camera 0)
//                                   ./hand_example video.mp4  (a file)
//
// In your real Qt app you would skip cv::imshow and instead paint the QImage
// into a QLabel / QWidget / QML VideoOutput — the HandClient + HandVisualizer
// usage is identical.

#include <chrono>
#include <cstdlib>
#include <iostream>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <QCoreApplication>

#include "hand_client.h"
#include "hand_visualizer.h"

int main(int argc, char** argv) {
    QCoreApplication app(argc, argv);  // needed for Qt font/JSON machinery

    cv::VideoCapture cap;
    if (argc > 1) cap.open(argv[1]);
    else          cap.open(0);
    if (!cap.isOpened()) { std::cerr << "cannot open video source\n"; return 1; }

    handbridge::HandClient client;
    if (!client.connect()) {
        std::cerr << client.lastError().toStdString() << "\n";
        return 1;
    }
    std::cout << "connected to hand service\n";

    handbridge::HandVisualizer viz;
    viz.setFontFamily("Noto Sans CJK SC");  // any installed CJK family

    using clock = std::chrono::steady_clock;
    auto last = clock::now();
    double fps = 0.0;

    cv::Mat frame;
    handbridge::HandResult result;
    while (cap.read(frame)) {
        if (frame.cols > handbridge::MAX_WIDTH || frame.rows > handbridge::MAX_HEIGHT)
            cv::resize(frame, frame, cv::Size(), 0.5, 0.5);

        if (!client.process(frame, result)) {
            std::cerr << "process failed: " << client.lastError().toStdString() << "\n";
            break;
        }

        // End-to-end FPS measured on the C++ side (most accurate for the UI).
        auto now = clock::now();
        double dt = std::chrono::duration<double>(now - last).count();
        last = now;
        if (dt > 0) fps = 0.9 * fps + 0.1 * (1.0 / dt);  // smoothed

        QImage canvas = handbridge::matToQImage(frame);
        viz.draw(canvas, result, fps);

        // QImage(RGB888) → cv::Mat(BGR) just for this demo window.
        cv::Mat shown(canvas.height(), canvas.width(), CV_8UC3,
                      const_cast<uchar*>(canvas.bits()), canvas.bytesPerLine());
        cv::cvtColor(shown, shown, cv::COLOR_RGB2BGR);
        cv::imshow("Hand (C++ bridge)", shown);
        if ((cv::waitKey(1) & 0xFF) == 'q') break;
    }

    client.disconnect();
    return 0;
}
