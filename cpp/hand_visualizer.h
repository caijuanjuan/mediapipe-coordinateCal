// HandVisualizer — C++/Qt port of utils/visualizer.py.
//
// Draws the hand skeleton, per-landmark keypoints, per-hand gesture labels,
// FPS and model name onto a QImage, using QPainter (native CJK text support).
//
//     HandVisualizer viz;
//     QImage canvas = matToQImage(bgrFrame);   // see hand_visualizer.cpp helper
//     viz.draw(canvas, result, fps);
//     // show `canvas` in a QLabel / QWidget / QML image, etc.
#pragma once

#include <QImage>
#include <QString>

#include "hand_client.h"

namespace handbridge {

// Convert a BGR CV_8UC3 cv::Mat to an RGB QImage (deep copy — safe to keep).
QImage matToQImage(const cv::Mat& bgr);

class HandVisualizer {
public:
    HandVisualizer() = default;

    // Set the font family used for (Chinese) gesture labels. Pass a family that
    // contains CJK glyphs, e.g. "Noto Sans CJK SC", "WenQuanYi Micro Hei",
    // "Microsoft YaHei". Defaults to the system UI font.
    void setFontFamily(const QString& family) { fontFamily_ = family; }

    // Draw all overlays onto `canvas` (format QImage::Format_RGB888 or _ARGB32)
    // in place. `fps` is what gets rendered top-left — pass your own end-to-end
    // measurement, or result.fps to mirror the service's inference rate.
    void draw(QImage& canvas, const HandResult& result, double fps) const;

private:
    QString fontFamily_;
};

}  // namespace handbridge
