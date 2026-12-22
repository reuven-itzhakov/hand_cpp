#include "PipelineVisualizer.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <sys/stat.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace {

constexpr int kDetVisScale = 3; // 192 -> 576
constexpr int kLmVisScale = 3;  // 224 -> 672
constexpr int kHeaderH = 38;

constexpr int kHandEdges[21][2] = {
    {0, 1}, {1, 2}, {2, 3}, {3, 4},         // Thumb
    {0, 5}, {5, 6}, {6, 7}, {7, 8},         // Index
    {5, 9}, {9, 10}, {10, 11}, {11, 12},    // Middle
    {9, 13}, {13, 14}, {14, 15}, {15, 16},  // Ring
    {13, 17}, {0, 17}, {17, 18}, {18, 19}, {19, 20} // Pinky + palm
};

cv::Scalar edgeColor(int edge_idx) {
    if (edge_idx <= 3) return cv::Scalar(0, 165, 255);    // Thumb: orange
    if (edge_idx <= 7) return cv::Scalar(0, 230, 0);      // Index: green
    if (edge_idx >= 9 && edge_idx <= 11) return cv::Scalar(255, 230, 0);   // Middle: cyan
    if (edge_idx >= 13 && edge_idx <= 15) return cv::Scalar(255, 0, 255);  // Ring: magenta
    if (edge_idx >= 18) return cv::Scalar(0, 255, 255);   // Pinky: yellow
    return cv::Scalar(210, 210, 210);                     // Palm bridges: light gray
}

inline double radToDeg(float rad) {
    return static_cast<double>(rad) * (180.0 / M_PI);
}

std::string fmtFloat(double v, int prec = 2) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

bool mkdirRecursive(const std::string& path) {
    if (path.empty()) return false;
    std::string current;
    if (path[0] == '/') current = "/";

    std::stringstream ss(path);
    std::string part;
    while (std::getline(ss, part, '/')) {
        if (part.empty()) continue;
        if (!current.empty() && current.back() != '/') current += '/';
        current += part;
        if (::mkdir(current.c_str(), 0755) != 0 && errno != EEXIST) {
            return false;
        }
    }
    return true;
}

cv::Mat addHeader(const cv::Mat& img, const std::string& text, int header_h = kHeaderH) {
    cv::Mat out(img.rows + header_h, img.cols, CV_8UC3, cv::Scalar(32, 32, 32));
    img.copyTo(out(cv::Rect(0, header_h, img.cols, img.rows)));
    cv::putText(out, text, cv::Point(10, header_h - 12),
                cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(245, 245, 245), 1, cv::LINE_AA);
    return out;
}

cv::Mat makeMessagePanel(int w, int h, const std::string& line1, const std::string& line2) {
    cv::Mat panel(h, w, CV_8UC3, cv::Scalar(42, 42, 46));
    cv::rectangle(panel, cv::Rect(2, 2, w - 4, h - 4), cv::Scalar(90, 90, 100), 1);
    cv::putText(panel, line1, cv::Point(28, h / 2 - 12),
                cv::FONT_HERSHEY_SIMPLEX, 0.72, cv::Scalar(180, 220, 255), 2, cv::LINE_AA);
    cv::putText(panel, line2, cv::Point(28, h / 2 + 22),
                cv::FONT_HERSHEY_SIMPLEX, 0.52, cv::Scalar(200, 200, 200), 1, cv::LINE_AA);
    return panel;
}

void drawBox(cv::Mat& img, const DebugDetection& det, double scale,
             const cv::Scalar& color, int thickness) {
    int x1 = static_cast<int>(std::round((det.cx - det.w * 0.5f) * scale));
    int y1 = static_cast<int>(std::round((det.cy - det.h * 0.5f) * scale));
    int x2 = static_cast<int>(std::round((det.cx + det.w * 0.5f) * scale));
    int y2 = static_cast<int>(std::round((det.cy + det.h * 0.5f) * scale));
    cv::rectangle(img, cv::Point(x1, y1), cv::Point(x2, y2), color, thickness, cv::LINE_AA);
}

void drawPalmKeypoints(cv::Mat& img, const DebugDetection& det, double scale, bool label_all) {
    for (int k = 0; k < 7; ++k) {
        cv::Point p(static_cast<int>(std::round(det.keypoints[k].x * scale)),
                    static_cast<int>(std::round(det.keypoints[k].y * scale)));
        cv::Scalar c = (k == 0 || k == 2) ? cv::Scalar(0, 255, 255) : cv::Scalar(255, 160, 40);
        cv::circle(img, p, (k == 0 || k == 2) ? 6 : 4, c, -1, cv::LINE_AA);
        if (label_all || k == 0 || k == 2) {
            cv::putText(img, "k" + std::to_string(k), p + cv::Point(6, -6),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv::LINE_AA);
        }
    }
    cv::Point p0(static_cast<int>(std::round(det.keypoints[0].x * scale)),
                 static_cast<int>(std::round(det.keypoints[0].y * scale)));
    cv::Point p2(static_cast<int>(std::round(det.keypoints[2].x * scale)),
                 static_cast<int>(std::round(det.keypoints[2].y * scale)));
    cv::arrowedLine(img, p0, p2, cv::Scalar(0, 255, 255), 2, cv::LINE_AA, 0, 0.18);
}

void drawRotatedRoi(cv::Mat& img, const RoiInfo& roi, double scale,
                    const cv::Scalar& color, const std::string& label, bool draw_affine_pts) {
    if (!roi.valid) return;
    float hs = roi.size * 0.5f;
    float c = std::cos(roi.rotation);
    float s = std::sin(roi.rotation);

    auto mapPt = [&](float lx, float ly) -> cv::Point {
        float ox = roi.cx + (lx * c - ly * s);
        float oy = roi.cy + (lx * s + ly * c);
        return cv::Point(static_cast<int>(std::round(ox * scale)),
                         static_cast<int>(std::round(oy * scale)));
    };

    cv::Point tl = mapPt(-hs, -hs);
    cv::Point tr = mapPt( hs, -hs);
    cv::Point br = mapPt( hs,  hs);
    cv::Point bl = mapPt(-hs,  hs);
    cv::Point ctr = mapPt(0.0f, 0.0f);
    cv::Point mid_top((tl.x + tr.x) / 2, (tl.y + tr.y) / 2);

    cv::line(img, tl, tr, color, 2, cv::LINE_AA);
    cv::line(img, tr, br, color, 2, cv::LINE_AA);
    cv::line(img, br, bl, color, 2, cv::LINE_AA);
    cv::line(img, bl, tl, color, 2, cv::LINE_AA);
    cv::arrowedLine(img, ctr, mid_top, color, 2, cv::LINE_AA, 0, 0.16);
    cv::circle(img, ctr, 4, color, -1, cv::LINE_AA);

    cv::putText(img, label, tl + cv::Point(4, -6),
                cv::FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv::LINE_AA);

    if (draw_affine_pts) {
        const cv::Point pts[3] = {tl, tr, bl};
        const char* names[3] = {"P0(TL)", "P1(TR)", "P2(BL)"};
        for (int i = 0; i < 3; ++i) {
            cv::circle(img, pts[i], 6, cv::Scalar(0, 255, 255), -1, cv::LINE_AA);
            cv::circle(img, pts[i], 6, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
            cv::putText(img, names[i], pts[i] + cv::Point(8, 5),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
        }
    }
}

void drawPointsOnly(cv::Mat& img, const std::vector<cv::Point2f>& lms, double scale,
                    const cv::Scalar& dot_color) {
    for (size_t i = 0; i < lms.size(); ++i) {
        cv::Point p(static_cast<int>(std::round(lms[i].x * scale)),
                    static_cast<int>(std::round(lms[i].y * scale)));
        cv::circle(img, p, 5, dot_color, -1, cv::LINE_AA);
        cv::circle(img, p, 5, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
        cv::putText(img, std::to_string(i), p + cv::Point(6, -5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }
}

void drawSkeleton(cv::Mat& img, const std::vector<cv::Point2f>& lms, double scale,
                  const std::string& finger_mask, bool show_indices) {
    if (lms.size() < 21) return;

    for (int e = 0; e < 21; ++e) {
        int a = kHandEdges[e][0];
        int b = kHandEdges[e][1];
        cv::Point pa(static_cast<int>(std::round(lms[a].x * scale)),
                     static_cast<int>(std::round(lms[a].y * scale)));
        cv::Point pb(static_cast<int>(std::round(lms[b].x * scale)),
                     static_cast<int>(std::round(lms[b].y * scale)));
        cv::line(img, pa, pb, edgeColor(e), 2, cv::LINE_AA);
    }

    const int tips[5] = {4, 8, 12, 16, 20};
    for (int i = 0; i < 21; ++i) {
        cv::Point p(static_cast<int>(std::round(lms[i].x * scale)),
                    static_cast<int>(std::round(lms[i].y * scale)));
        cv::Scalar c(240, 240, 240);
        int radius = 4;

        if (finger_mask.size() == 5) {
            for (int f = 0; f < 5; ++f) {
                if (i == tips[f]) {
                    c = (finger_mask[f] == '1') ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
                    radius = 7;
                    break;
                }
            }
        }
        cv::circle(img, p, radius, c, -1, cv::LINE_AA);
        cv::circle(img, p, radius, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
        if (show_indices) {
            cv::putText(img, std::to_string(i), p + cv::Point(6, -5),
                        cv::FONT_HERSHEY_SIMPLEX, 0.40, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
        }
    }
}

void drawCountingVectors(cv::Mat& img, const std::vector<cv::Point2f>& lms, double scale,
                         const std::string& hand_type) {
    if (lms.size() < 21) return;
    float palm_top_x = (lms[5].x + lms[9].x + lms[13].x) / 3.0f;
    float palm_top_y = (lms[5].y + lms[9].y + lms[13].y) / 3.0f;
    float ax = palm_top_x - lms[0].x;
    float ay = palm_top_y - lms[0].y;
    float axis_len = std::hypot(ax, ay);
    if (axis_len < 1e-4f) return;

    float ux = ax / axis_len;
    float uy = ay / axis_len;
    bool is_right = (hand_type == "Right");
    float px = is_right ? -uy : uy;
    float py = is_right ? ux : -ux;

    cv::Point wrist(static_cast<int>(std::round(lms[0].x * scale)),
                    static_cast<int>(std::round(lms[0].y * scale)));
    cv::Point u_end(static_cast<int>(std::round((lms[0].x + ux * axis_len * 0.9f) * scale)),
                    static_cast<int>(std::round((lms[0].y + uy * axis_len * 0.9f) * scale)));
    cv::Point p_end(static_cast<int>(std::round((lms[0].x + px * axis_len * 0.55f) * scale)),
                    static_cast<int>(std::round((lms[0].y + py * axis_len * 0.55f) * scale)));

    cv::arrowedLine(img, wrist, u_end, cv::Scalar(255, 180, 0), 2, cv::LINE_AA, 0, 0.16);
    cv::putText(img, "u", u_end + cv::Point(5, 0),
                cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(255, 180, 0), 1, cv::LINE_AA);

    cv::arrowedLine(img, wrist, p_end, cv::Scalar(0, 140, 255), 2, cv::LINE_AA, 0, 0.16);
    cv::putText(img, "p(thumb)", p_end + cv::Point(5, 0),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 140, 255), 1, cv::LINE_AA);
}

void drawTile(cv::Mat& board, const cv::Mat& img, int x, int y, int tile_w, int tile_h,
              const std::string& title) {
    const int bar_h = 34;
    const int content_h = tile_h - bar_h;
    cv::rectangle(board, cv::Rect(x, y, tile_w, tile_h), cv::Scalar(20, 20, 24), -1);
    cv::rectangle(board, cv::Rect(x, y, tile_w, bar_h), cv::Scalar(52, 56, 66), -1);
    cv::putText(board, title, cv::Point(x + 10, y + 23),
                cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(240, 240, 245), 1, cv::LINE_AA);

    if (!img.empty()) {
        double s = std::min(static_cast<double>(tile_w - 6) / img.cols,
                            static_cast<double>(content_h - 6) / img.rows);
        int nw = std::max(1, static_cast<int>(std::round(img.cols * s)));
        int nh = std::max(1, static_cast<int>(std::round(img.rows * s)));
        cv::Mat resized;
        cv::resize(img, resized, cv::Size(nw, nh), 0, 0, cv::INTER_AREA);
        int ox = x + (tile_w - nw) / 2;
        int oy = y + bar_h + (content_h - nh) / 2;
        resized.copyTo(board(cv::Rect(ox, oy, nw, nh)));
    }
    cv::rectangle(board, cv::Rect(x, y, tile_w, tile_h), cv::Scalar(95, 100, 115), 1);
}

cv::Mat buildFlowBoard(const PipelineDebug& dbg, const std::string& mode_str,
                       const cv::Mat& p1, const cv::Mat& p2, const cv::Mat& p3,
                       const cv::Mat& p4, const cv::Mat& p5, const cv::Mat& p6,
                       const cv::Mat& p7, const cv::Mat& p8) {
    const int tile_w = 380;
    const int tile_h = 360;
    const int gap = 22;
    const int margin = 20;
    const int banner_h = 64;

    const int board_w = margin * 2 + 4 * tile_w + 3 * gap;
    const int board_h = banner_h + margin + 2 * tile_h + gap + margin;
    cv::Mat board(board_h, board_w, CV_8UC3, cv::Scalar(28, 30, 36));

    std::string banner = "System Flow | Mode: " + mode_str +
                         " | Hand: " + (dbg.hand_type.empty() ? "-" : dbg.hand_type) +
                         " | Fingers: " + std::to_string(dbg.raised_fingers) +
                         " (" + (dbg.finger_mask.empty() ? "-----" : dbg.finger_mask) + ")" +
                         " | lm_score: " + fmtFloat(dbg.lm_presence_score) +
                         " | ROI rot: " + fmtFloat(radToDeg(dbg.active_roi.rotation), 1) + " deg";
    cv::rectangle(board, cv::Rect(0, 0, board_w, banner_h), cv::Scalar(40, 44, 54), -1);
    cv::putText(board, banner, cv::Point(margin, 41),
                cv::FONT_HERSHEY_SIMPLEX, 0.72, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);

    const cv::Mat* imgs[8] = {&p1, &p2, &p3, &p4, &p5, &p6, &p7, &p8};
    const std::string titles[8] = {
        "1. Raw Input (BGR)",
        "2. Model 1 Input (192x192 Letterbox)",
        "3. Model 1 Output (NMS + 7 kp)",
        "4. ROI + Affine src_pts (Orig)",
        "5. Model 2 Input (224x224 warpAffine)",
        "6. Model 2 Output: Points (224x224)",
        "7. Model 2 Output: Skeleton (224x224)",
        "8. Inv Affine + Result + Next ROI"
    };

    for (int i = 0; i < 8; ++i) {
        int r = i / 4;
        int c = i % 4;
        int x = margin + c * (tile_w + gap);
        int y = banner_h + margin + r * (tile_h + gap);
        drawTile(board, *imgs[i], x, y, tile_w, tile_h, titles[i]);

        if (c < 3) {
            int ax1 = x + tile_w + 2;
            int ax2 = x + tile_w + gap - 2;
            int ay = y + tile_h / 2;
            cv::arrowedLine(board, cv::Point(ax1, ay), cv::Point(ax2, ay),
                            cv::Scalar(0, 220, 255), 2, cv::LINE_AA, 0, 0.35);
        }
    }

    int row0_bottom = banner_h + margin + tile_h;
    int row1_top = row0_bottom + gap;
    cv::line(board, cv::Point(margin + 3 * (tile_w + gap) + tile_w / 2, row0_bottom + 2),
             cv::Point(margin + 3 * (tile_w + gap) + tile_w / 2, row0_bottom + gap / 2),
             cv::Scalar(0, 220, 255), 2, cv::LINE_AA);
    cv::line(board, cv::Point(margin + 3 * (tile_w + gap) + tile_w / 2, row0_bottom + gap / 2),
             cv::Point(margin + tile_w / 2, row0_bottom + gap / 2),
             cv::Scalar(0, 220, 255), 2, cv::LINE_AA);
    cv::arrowedLine(board, cv::Point(margin + tile_w / 2, row0_bottom + gap / 2),
                    cv::Point(margin + tile_w / 2, row1_top - 2),
                    cv::Scalar(0, 220, 255), 2, cv::LINE_AA, 0, 0.45);
    return board;
}

void writeMatrix(std::ostream& os, const std::string& name, const cv::Mat& m) {
    os << name << ":\n";
    if (m.empty() || m.rows != 2 || m.cols != 3 || m.type() != CV_64F) {
        os << "  (unavailable)\n";
        return;
    }
    os << std::fixed << std::setprecision(6);
    for (int r = 0; r < 2; ++r) {
        os << "  [ " << std::setw(12) << m.at<double>(r, 0) << ", "
           << std::setw(12) << m.at<double>(r, 1) << ", "
           << std::setw(12) << m.at<double>(r, 2) << " ]\n";
    }
}

void writeTransformReport(const std::string& path, size_t frame_idx,
                          const std::string& mode_str, const PipelineDebug& dbg) {
    std::ofstream os(path);
    if (!os.is_open()) return;

    os << "frame_idx: " << frame_idx << "\n";
    os << "mode: " << mode_str << "\n";
    os << "orig_size: " << dbg.orig_bgr.cols << "x" << dbg.orig_bgr.rows << "\n";
    os << "det_succeeded: " << (dbg.det_succeeded ? "true" : "false") << "\n";
    os << "lm_succeeded: " << (dbg.lm_succeeded ? "true" : "false") << "\n";
    os << "tracking_fallback: " << (dbg.tracking_fallback ? "true" : "false") << "\n\n";

    os << std::fixed << std::setprecision(4);
    if (dbg.used_detector) {
        os << "[Model 1: Palm Detector (192x192 Letterbox)]\n";
        os << "scale: " << dbg.det_scale << ", resized: " << dbg.det_new_w << "x" << dbg.det_new_h
           << ", pad_x: " << dbg.det_pad_x << ", pad_y: " << dbg.det_pad_y << "\n";
        os << "candidates_above_threshold: " << dbg.raw_candidates_count << "\n";
        if (dbg.det_succeeded) {
            os << "best_score: " << dbg.det_best_orig.score
               << ", top_anchor_idx: " << dbg.det_best_orig.anchor_idx
               << ", anchor_192: (" << dbg.det_best_orig.anchor_192.x
               << ", " << dbg.det_best_orig.anchor_192.y << ")\n";
            os << "best_box_orig: cx=" << dbg.det_best_orig.cx << ", cy=" << dbg.det_best_orig.cy
               << ", w=" << dbg.det_best_orig.w << ", h=" << dbg.det_best_orig.h << "\n";
            for (int k = 0; k < 7; ++k) {
                os << "  kp[" << k << "] orig=(" << dbg.det_best_orig.keypoints[k].x
                   << ", " << dbg.det_best_orig.keypoints[k].y << ")\n";
            }
        }
        os << "\n";
    }

    if (dbg.tracking_fallback && dbg.failed_prev_roi.valid) {
        os << "[Failed Previous ROI]\n";
        os << "cx=" << dbg.failed_prev_roi.cx << ", cy=" << dbg.failed_prev_roi.cy
           << ", size=" << dbg.failed_prev_roi.size
           << ", rot_deg=" << radToDeg(dbg.failed_prev_roi.rotation)
           << ", failed_lm_score=" << dbg.lm_failed_score << "\n\n";
    }

    os << "[Active ROI & Affine Transform]\n";
    os << "active_roi: cx=" << dbg.active_roi.cx << ", cy=" << dbg.active_roi.cy
       << ", size=" << dbg.active_roi.size
       << ", rot_rad=" << dbg.active_roi.rotation
       << ", rot_deg=" << radToDeg(dbg.active_roi.rotation) << "\n";
    for (int i = 0; i < 3; ++i) {
        os << "  pt" << i << ": src=(" << dbg.src_pts[i].x << ", " << dbg.src_pts[i].y
           << ") -> dst=(" << dbg.dst_pts[i].x << ", " << dbg.dst_pts[i].y << ")\n";
    }
    writeMatrix(os, "affine_mat (orig -> 224)", dbg.affine_mat);
    writeMatrix(os, "inv_affine_mat (224 -> orig)", dbg.inv_affine_mat);
    os << "\n";

    os << "[Model 2: Landmarks & Counting Result]\n";
    os << "lm_presence_score: " << dbg.lm_presence_score
       << ", coord_scale_detected: " << dbg.lm_coord_scale << "\n";
    os << "hand_type: " << dbg.hand_type
       << ", raised_fingers: " << dbg.raised_fingers
       << ", finger_mask: " << dbg.finger_mask << "\n";
    if (dbg.next_roi.valid) {
        os << "next_roi: cx=" << dbg.next_roi.cx << ", cy=" << dbg.next_roi.cy
           << ", size=" << dbg.next_roi.size
           << ", rot_deg=" << radToDeg(dbg.next_roi.rotation) << "\n";
    }
    os << "\n";

    if (dbg.lm_224.size() == 21 && dbg.lm_orig_f.size() == 21 && dbg.lm_z_raw.size() == 21) {
        os << "idx,x_224,y_224,z_raw,x_orig_f,y_orig_f,x_orig_int,y_orig_int\n";
        for (int i = 0; i < 21; ++i) {
            os << i << ','
               << dbg.lm_224[i].x << ',' << dbg.lm_224[i].y << ',' << dbg.lm_z_raw[i] << ','
               << dbg.lm_orig_f[i].x << ',' << dbg.lm_orig_f[i].y << ','
               << static_cast<int>(std::round(dbg.lm_orig_f[i].x)) << ','
               << static_cast<int>(std::round(dbg.lm_orig_f[i].y)) << '\n';
        }
    }
}

} // namespace

std::string savePipelineSnapshot(const std::string& base_dir,
                                 const std::string& tag,
                                 size_t frame_idx,
                                 const PipelineDebug& dbg) {
    if (dbg.orig_bgr.empty()) return "";

    std::ostringstream dir_ss;
    dir_ss << base_dir << "/frame_" << std::setw(5) << std::setfill('0') << frame_idx
           << "_" << tag;
    const std::string dir = dir_ss.str();
    if (!mkdirRecursive(dir)) {
        std::cerr << "ERROR: Failed to create directory: " << dir << "\n";
        return "";
    }

    const std::string mode_str = dbg.tracking_fallback ? "FALLBACK"
                               : (dbg.used_detector ? "DETECT" : "TRACKING");

    const double orig_vis_scale = std::min(3.0, std::max(1.0, 960.0 / std::max(1, dbg.orig_bgr.cols)));
    const cv::Size orig_vis_size(static_cast<int>(std::round(dbg.orig_bgr.cols * orig_vis_scale)),
                                 static_cast<int>(std::round(dbg.orig_bgr.rows * orig_vis_scale)));

    // 01: Raw input
    cv::imwrite(dir + "/01_raw_input.png", dbg.orig_bgr);
    cv::Mat board_p1 = dbg.orig_bgr;

    // 02 & 03: Model 1 input/output (if executed)
    cv::Mat board_p2;
    cv::Mat board_p3;
    if (!dbg.det_input_192_bgr.empty()) {
        cv::imwrite(dir + "/02_det_input_192x192.png", dbg.det_input_192_bgr);
        board_p2 = dbg.det_input_192_bgr;

        cv::Mat det_vis;
        cv::resize(dbg.det_input_192_bgr, det_vis,
                   cv::Size(192 * kDetVisScale, 192 * kDetVisScale), 0, 0, cv::INTER_LINEAR);
        for (const auto& cand : dbg.det_candidates_192) {
            drawBox(det_vis, cand, kDetVisScale, cv::Scalar(0, 140, 255), 1);
        }
        if (dbg.det_succeeded) {
            drawBox(det_vis, dbg.det_best_192, kDetVisScale, cv::Scalar(0, 255, 0), 2);
            cv::Point anc(static_cast<int>(std::round(dbg.det_best_192.anchor_192.x * kDetVisScale)),
                          static_cast<int>(std::round(dbg.det_best_192.anchor_192.y * kDetVisScale)));
            cv::drawMarker(det_vis, anc, cv::Scalar(255, 0, 255), cv::MARKER_CROSS, 16, 2);
            cv::putText(det_vis, "anc#" + std::to_string(dbg.det_best_192.anchor_idx),
                        anc + cv::Point(8, 14), cv::FONT_HERSHEY_SIMPLEX, 0.45,
                        cv::Scalar(255, 0, 255), 1, cv::LINE_AA);
            drawPalmKeypoints(det_vis, dbg.det_best_192, kDetVisScale, true);
        }
        std::string hdr3 = "Model 1 Output (192x192) | cands=" + std::to_string(dbg.raw_candidates_count) +
                           " | score=" + fmtFloat(dbg.det_best_192.score);
        cv::Mat det_out = addHeader(det_vis, hdr3);
        cv::imwrite(dir + "/03_det_output_192x192.png", det_out);
        board_p3 = det_vis;
    } else {
        board_p2 = makeMessagePanel(576, 576, "Model 1 SKIPPED", "Tracking mode reuses prev_roi_");
        board_p3 = makeMessagePanel(576, 576, "No Palm Detection", "Skipped straight to Model 2");
    }

    // 04: Detection & ROI + affine source corners in original image space
    cv::Mat roi_vis;
    cv::resize(dbg.orig_bgr, roi_vis, orig_vis_size, 0, 0, cv::INTER_LINEAR);
    if (dbg.tracking_fallback && dbg.failed_prev_roi.valid) {
        drawRotatedRoi(roi_vis, dbg.failed_prev_roi, orig_vis_scale,
                       cv::Scalar(0, 0, 255),
                       "FAILED ROI (score=" + fmtFloat(dbg.lm_failed_score) + ")", false);
    }
    if (dbg.det_succeeded) {
        drawBox(roi_vis, dbg.det_best_orig, orig_vis_scale, cv::Scalar(0, 255, 0), 2);
        drawPalmKeypoints(roi_vis, dbg.det_best_orig, orig_vis_scale, false);
    }
    if (dbg.active_roi.valid) {
        drawRotatedRoi(roi_vis, dbg.active_roi, orig_vis_scale,
                       cv::Scalar(255, 255, 0),
                       "active_roi (" + fmtFloat(radToDeg(dbg.active_roi.rotation), 1) + " deg)", true);
    }
    std::string hdr4 = "Mode: " + mode_str + " | size=" + fmtFloat(dbg.active_roi.size, 1) +
                       "px | rot=" + fmtFloat(radToDeg(dbg.active_roi.rotation), 1) + " deg";
    cv::imwrite(dir + "/04_det_and_roi_original.png", addHeader(roi_vis, hdr4));
    cv::Mat board_p4 = roi_vis;

    // 05: Model 2 clean affine crop input (224x224)
    cv::Mat board_p5;
    cv::Mat board_p6;
    cv::Mat board_p7;
    if (!dbg.lm_input_224_bgr.empty()) {
        cv::imwrite(dir + "/05_lm_input_affine_224x224.png", dbg.lm_input_224_bgr);
        board_p5 = dbg.lm_input_224_bgr;

        cv::Mat lm_base;
        cv::resize(dbg.lm_input_224_bgr, lm_base,
                   cv::Size(224 * kLmVisScale, 224 * kLmVisScale), 0, 0, cv::INTER_LINEAR);

        // 06: Points only in 224x224
        cv::Mat pts_224 = lm_base.clone();
        if (dbg.lm_224.size() == 21) {
            drawPointsOnly(pts_224, dbg.lm_224, kLmVisScale, cv::Scalar(0, 255, 0));
        }
        std::string hdr6 = "Model 2 Points (224x224) | presence=" + fmtFloat(dbg.lm_presence_score) +
                           " | scale=" + fmtFloat(dbg.lm_coord_scale, 0);
        cv::imwrite(dir + "/06_lm_output_points_224x224.png", addHeader(pts_224, hdr6));
        board_p6 = pts_224;

        // 07: Skeleton in 224x224
        cv::Mat skel_224 = lm_base.clone();
        if (dbg.lm_224.size() == 21) {
            drawSkeleton(skel_224, dbg.lm_224, kLmVisScale, dbg.finger_mask, true);
        }
        std::string hdr7 = "Model 2 Skeleton (224x224) | mask=" +
                           (dbg.finger_mask.empty() ? "-----" : dbg.finger_mask);
        cv::imwrite(dir + "/07_lm_output_skeleton_224x224.png", addHeader(skel_224, hdr7));
        board_p7 = skel_224;
    } else {
        board_p5 = makeMessagePanel(672, 672, "Model 2 NOT RUN", "Palm detector returned false");
        board_p6 = board_p5;
        board_p7 = board_p5;
    }

    // 08: Points only in original frame space (after inverse affine)
    cv::Mat pts_orig;
    cv::resize(dbg.orig_bgr, pts_orig, orig_vis_size, 0, 0, cv::INTER_LINEAR);
    if (dbg.lm_orig_f.size() == 21) {
        drawPointsOnly(pts_orig, dbg.lm_orig_f, orig_vis_scale, cv::Scalar(0, 255, 180));
    }
    cv::imwrite(dir + "/08_final_points_original.png",
                addHeader(pts_orig, "After inv_affine: 21 Landmarks in Original Space"));

    // 09: Final skeleton + counting vectors + next ROI
    cv::Mat final_orig;
    cv::resize(dbg.orig_bgr, final_orig, orig_vis_size, 0, 0, cv::INTER_LINEAR);
    if (dbg.lm_orig_f.size() == 21) {
        drawSkeleton(final_orig, dbg.lm_orig_f, orig_vis_scale, dbg.finger_mask, false);
        drawCountingVectors(final_orig, dbg.lm_orig_f, orig_vis_scale, dbg.hand_type);
    }
    if (dbg.next_roi.valid) {
        drawRotatedRoi(final_orig, dbg.next_roi, orig_vis_scale,
                       cv::Scalar(120, 255, 120),
                       "next_roi (" + fmtFloat(radToDeg(dbg.next_roi.rotation), 1) + " deg)", false);
    }
    std::string hdr9 = "Final | Hand: " + (dbg.hand_type.empty() ? "-" : dbg.hand_type) +
                       " | Count: " + std::to_string(dbg.raised_fingers) +
                       " | Mask: " + (dbg.finger_mask.empty() ? "-----" : dbg.finger_mask);
    cv::imwrite(dir + "/09_final_skeleton_and_next_roi.png", addHeader(final_orig, hdr9));
    cv::Mat board_p8 = final_orig;

    // 10: Combined 8-panel flow board
    cv::Mat board = buildFlowBoard(dbg, mode_str, board_p1, board_p2, board_p3, board_p4,
                                   board_p5, board_p6, board_p7, board_p8);
    cv::imwrite(dir + "/10_flow_board.png", board);

    writeTransformReport(dir + "/transform_info.txt", frame_idx, mode_str, dbg);
    return dir;
}