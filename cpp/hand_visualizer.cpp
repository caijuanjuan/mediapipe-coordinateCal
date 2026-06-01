#include "hand_visualizer.h"

#include <array>

#include <QBrush>
#include <QColor>
#include <QFont>
#include <QFontMetricsF>
#include <QPainter>
#include <QPen>
#include <QPointF>

#include <opencv2/imgproc.hpp>

namespace handbridge {

namespace {

// ── Mirror of config.py ────────────────────────────────────────────────────
// Hand skeleton connections (landmark index pairs).
constexpr std::array<std::pair<int, int>, 24> kConnections = {{
    {0,1},{1,2},{2,3},{3,4},        // thumb
    {0,5},{5,6},{6,7},{7,8},        // index
    {0,9},{9,10},{10,11},{11,12},   // middle
    {0,13},{13,14},{14,15},{15,16}, // ring
    {0,17},{17,18},{18,19},{19,20}, // pinky
    {5,9},{9,13},{13,17},           // palm cross-links
}};

// Per-landmark colors, RGB (config.py stores BGR — converted here).
const std::array<QRgb, 21> kLandmarkRGB = {{
    qRgb(255,255,255),                                              // 0  wrist
    qRgb(255, 80, 80), qRgb(235, 60, 60), qRgb(215, 40, 40), qRgb(195, 20, 20),   // thumb
    qRgb(255,255, 80), qRgb(235,235, 60), qRgb(215,215, 40), qRgb(195,195, 20),   // index
    qRgb( 80,255, 80), qRgb( 60,235, 60), qRgb( 40,215, 40), qRgb( 20,195, 20),   // middle
    qRgb( 80, 80,255), qRgb( 60, 60,235), qRgb( 40, 40,215), qRgb( 20, 20,195),   // ring
    qRgb(255, 80,255), qRgb(235, 60,235), qRgb(215, 40,215), qRgb(195, 20,195),   // pinky
}};

// Per-hand overlay palette, RGB (config.py BGR converted).
const std::array<QRgb, 4> kHandPaletteRGB = {{
    qRgb(120, 230,   0),   // green
    qRgb(255, 160,   0),   // orange
    qRgb(  0, 220, 255),   // cyan-yellow
    qRgb(255,  50, 220),   // purple
}};

constexpr float kScoreThresh = 0.3f;

void drawLabel(QPainter& p, const QString& text, QPointF org,
               const QColor& color, int pxSize) {
    if (text.isEmpty()) return;
    QFont f = p.font();
    f.setPixelSize(pxSize);
    p.setFont(f);

    QFontMetricsF fm(f);
    const qreal pad = 4;
    QRectF tight = fm.tightBoundingRect(text);
    const qreal w = tight.width()  + 2 * pad;
    const qreal h = fm.height()    + 2 * pad;

    // Clamp the box inside the image (matches the Python visualizer behaviour).
    const QRectF dev = p.viewport();
    qreal x = qBound<qreal>(0, org.x(), dev.width()  - w);
    qreal y = qBound<qreal>(0, org.y(), dev.height() - h);

    p.fillRect(QRectF(x, y, w, h), QColor(0, 0, 0));   // black background box
    p.setPen(color);
    p.drawText(QRectF(x, y, w, h), Qt::AlignCenter, text);
}

}  // namespace

QImage matToQImage(const cv::Mat& bgr) {
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    // Deep-copy so the QImage owns its pixels independent of `bgr`/`rgb`.
    return QImage(rgb.data, rgb.cols, rgb.rows,
                  static_cast<int>(rgb.step), QImage::Format_RGB888).copy();
}

void HandVisualizer::draw(QImage& canvas, const HandResult& result, double fps) const {
    QPainter p(&canvas);
    p.setRenderHint(QPainter::Antialiasing, true);
    if (!fontFamily_.isEmpty()) {
        QFont f = p.font();
        f.setFamily(fontFamily_);
        p.setFont(f);
    }

    // ── Skeleton + keypoints ────────────────────────────────────────────────
    for (int hi = 0; hi < result.hands.size(); ++hi) {
        const Hand& hand = result.hands[hi];
        const QColor handColor(kHandPaletteRGB[hi % kHandPaletteRGB.size()]);

        // skeleton
        QPen bone(handColor);
        bone.setWidth(2);
        p.setPen(bone);
        for (const auto& [a, b] : kConnections) {
            if (hand.scores[a] < kScoreThresh || hand.scores[b] < kScoreThresh) continue;
            p.drawLine(hand.keypoints[a], hand.keypoints[b]);
        }

        // keypoints (filled circle in landmark color + black outline)
        for (int j = 0; j < 21; ++j) {
            if (hand.scores[j] < kScoreThresh) continue;
            const QPointF c = hand.keypoints[j];
            p.setBrush(QColor(kLandmarkRGB[j]));
            p.setPen(QPen(QColor(0, 0, 0), 1));
            p.drawEllipse(c, 5, 5);
        }
    }

    // ── Gesture labels (near each wrist) ────────────────────────────────────
    for (int hi = 0; hi < result.hands.size(); ++hi) {
        const Hand& hand = result.hands[hi];
        const QColor handColor(kHandPaletteRGB[hi % kHandPaletteRGB.size()]);
        QString side = (hand.handedness == "Unknown" || hand.handedness.isEmpty())
                       ? QStringLiteral("?")
                       : hand.handedness.left(1);
        const QString label = QStringLiteral("%1 | %2").arg(side, hand.gesture);
        const QPointF wrist = hand.keypoints[0];
        drawLabel(p, label, QPointF(wrist.x(), wrist.y() - 24), handColor, 20);
    }

    // ── FPS (top-left) + model (top-right) ──────────────────────────────────
    drawLabel(p, QStringLiteral("FPS: %1").arg(fps, 0, 'f', 1),
              QPointF(10, 8), QColor(50, 230, 50), 22);

    const QString modelText = QStringLiteral("Model: %1").arg(result.model);
    QFont mf = p.font();
    mf.setPixelSize(22);
    const qreal tw = QFontMetricsF(mf).horizontalAdvance(modelText);
    drawLabel(p, modelText, QPointF(canvas.width() - tw - 16, 8),
              QColor(50, 200, 255), 22);
}

}  // namespace handbridge
