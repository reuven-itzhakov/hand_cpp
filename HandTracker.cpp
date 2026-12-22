#include "HandTracker.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace {
constexpr int kDetInputSize = 192;  // Square input resolution of Palm Detector model (192x192)
constexpr int kLmInputSize = 224;   // Square input resolution of Hand Landmark model (224x224)
constexpr int kNumAnchors = 2016;   // Total SSD anchors in palm detector output (1152 + 864)
constexpr int kNumLandmarks = 21;   // Number of anatomical hand landmarks in MediaPipe topology

/**
 * @brief Numerically stable logistic sigmoid converting raw logits to [0, 1].
 *
 * Formula: sigma(x) = 1 / (1 + exp(-clamp(x, -100, 100)))
 *
 * @param x Raw logit value from the palm detector confidence tensor.
 * @return Probability in [0.0f, 1.0f].
 *
 * @note Numerical edge case: at x = -100, exp(100.0f) exceeds FLT_MAX (~3.4e38)
 *       and yields +inf under IEEE-754, so 1 / (1 + +inf) cleanly evaluates to 0.0f without NaN.
 */
inline float sigmoid(float x) {
    // Clamp input to [-100, 100] to avoid unexpected behavior in exp(-x)
    x = std::max(-100.0f, std::min(100.0f, x));
    // Map unbounded logit to probability range [0.0, 1.0]
    return 1.0f / (1.0f + std::exp(-x));
}

/**
 * @brief Wraps an angle in radians into the canonical half-open interval [-pi, pi).
 *
 * Formula: theta_norm = theta - 2*pi * floor((theta + pi) / (2*pi))
 *
 * @param angle Input angle in radians (typically derived from atan2 + pi/2).
 * @return Equivalent angle in radians within [-pi, pi).
 *
 * @note Typical inputs lie in [-pi/2, 3*pi/2], so subtracting multiples of 2*pi
 *       incurs negligible single-precision floating-point cancellation error.
 */
inline float normalizeRadians(float angle) {
    // Shift by +pi, divide by 2*pi, and floor to wrap into a single [-pi, pi) period
    return angle - 2.0f * static_cast<float>(M_PI) *
           std::floor((angle + static_cast<float>(M_PI)) / (2.0f * static_cast<float>(M_PI)));
}
} // namespace

/**
 * @brief Initializes both TFLite models, allocates tensor arenas, and precomputes SSD anchors.
 *
 * @param detector_model_path Path to the palm detector FlatBuffer model.
 * @param landmark_model_path Path to the 21-landmark FlatBuffer model.
 * @param detection_con       Minimum palm detection confidence threshold in [0, 1].
 * @param tracking_con        Minimum hand presence score to retain tracking in [0, 1].
 * @param num_threads         Number of TFLite CPU worker threads (4 recommended for RPi 5).
 *
 * @pre Model files must exist, be readable, and match MediaPipe Float32 tensor schemas.
 * @post Models and interpreters are ready for inference; `anchors_` holds 2016 entries and `prev_roi_.valid == false`.
 * @throws std::runtime_error if loading, interpreter construction, or tensor allocation fails.
 *
 * @note Local `BuiltinOpResolver` objects may go out of scope after construction because
 *       `InterpreterBuilder` binds resolved kernel registrations without retaining a pointer to the resolver.
 */
HandTracker::HandTracker(const std::string& detector_model_path,
                         const std::string& landmark_model_path,
                         float detection_con,
                         float tracking_con,
                         int num_threads)
    : detection_con_(detection_con), tracking_con_(tracking_con) {
    // Memory-map/load palm detector FlatBuffer (must outlive det_interpreter_)
    det_model_ = tflite::FlatBufferModel::BuildFromFile(detector_model_path.c_str());
    if (!det_model_) {
        throw std::runtime_error("Failed to load detector model: " + detector_model_path);
    }

    // Register builtin TFLite ops and build the palm detector interpreter
    tflite::ops::builtin::BuiltinOpResolver det_resolver;
    tflite::InterpreterBuilder(*det_model_, det_resolver)(&det_interpreter_);
    if (!det_interpreter_) {
        throw std::runtime_error("Failed to create detector interpreter");
    }
    // Configure thread pool and pre-allocate persistent tensor arena before frame loop
    det_interpreter_->SetNumThreads(num_threads);
    if (det_interpreter_->AllocateTensors() != kTfLiteOk) {
        throw std::runtime_error("Failed to allocate detector tensors");
    }

    // Memory-map/load landmark FlatBuffer (must outlive lm_interpreter_)
    lm_model_ = tflite::FlatBufferModel::BuildFromFile(landmark_model_path.c_str());
    if (!lm_model_) {
        throw std::runtime_error("Failed to load landmark model: " + landmark_model_path);
    }

    // Build landmark interpreter and allocate its input/output tensor arena
    tflite::ops::builtin::BuiltinOpResolver lm_resolver;
    tflite::InterpreterBuilder(*lm_model_, lm_resolver)(&lm_interpreter_);
    if (!lm_interpreter_) {
        throw std::runtime_error("Failed to create landmark interpreter");
    }
    lm_interpreter_->SetNumThreads(num_threads);
    if (lm_interpreter_->AllocateTensors() != kTfLiteOk) {
        throw std::runtime_error("Failed to allocate landmark tensors");
    }

    // Precompute the 2016 SSD anchors once to avoid per-frame overhead
    generateAnchors();
}

/**
 * @brief Generates the 2016 normalized SSD anchor centers matching the 192x192 Palm Detector.
 *
 * Output rows follow fixed row-major order across two feature map scales:
 * - Layer 0 (stride 8): 24x24 grid with 2 anchors per cell -> 1152 anchors.
 * - Layers 1, 2, 3 (stride 16): 12x12 grid with 6 merged anchors per cell -> 864 anchors.
 * Each cell center (x, y) is normalized in [0, 1]^2 as ((x + 0.5) / grid, (y + 0.5) / grid).
 *
 * @post `anchors_.size() == kNumAnchors` (2016), aligned 1:1 with output tensor `[1, 2016, 18]`.
 */
void HandTracker::generateAnchors() {
    anchors_.clear();
    // Reserve exact capacity up front to prevent vector reallocations
    anchors_.reserve(kNumAnchors);

    // Layer 0: stride 8 -> 24x24 grid with 2 anchors per cell (1152 anchors)
    const int grid_24 = 24;
    for (int y = 0; y < grid_24; ++y) {
        for (int x = 0; x < grid_24; ++x) {
            // +0.5 places the anchor at the cell center rather than its top-left corner
            float xc = (x + 0.5f) / static_cast<float>(grid_24);
            float yc = (y + 0.5f) / static_cast<float>(grid_24);
            // Two anchors share this cell center for distinct aspect/scale priors in model training
            anchors_.push_back({xc, yc});
            anchors_.push_back({xc, yc});
        }
    }

    // Layers 1, 2, 3: stride 16 -> 12x12 grid with 6 anchors per cell (864 anchors)
    const int grid_12 = 12;
    for (int y = 0; y < grid_12; ++y) {
        for (int x = 0; x < grid_12; ++x) {
            // Normalized cell center in [0, 1]^2 for stride-16 feature maps
            float xc = (x + 0.5f) / static_cast<float>(grid_12);
            float yc = (y + 0.5f) / static_cast<float>(grid_12);
            // Six co-located anchors per cell (3 merged feature layers x 2 anchors each)
            for (int k = 0; k < 6; ++k) {
                anchors_.push_back({xc, yc});
            }
        }
    }
}

/**
 * @brief Runs full-frame palm detection on an RGB frame using the Palm Detector model.
 *
 * Processing pipeline:
 * 1. Aspect-preserving resize + symmetric zero padding (Letterbox) to 192x192.
 * 2. Normalization from [0, 255] to [0.0, 1.0] and TFLite inference.
 * 3. Confidence filtering above `detection_con_`, anchor offset decoding, and inverse
 *    projection back to original pixel coordinates: x_orig = (x_norm * 192 - pad_x) / scale.
 * 4. Overlap merging via Weighted NMS (IoU threshold 0.3) and selecting the top candidate.
 *
 * @param rgb_frame Non-empty input image (`cols > 0`, `rows > 0`) in `CV_8UC3` RGB order.
 * @param best_det  Output top-scoring palm detection in `rgb_frame` pixels when returning `true`.
 * @return `true` if inference succeeded and at least one anchor passed `detection_con_`.
 *
 * @pre `rgb_frame.cols > 0 && rgb_frame.rows > 0` (avoids division by zero in `scale`),
 *      `anchors_.size() == kNumAnchors`, and `det_interpreter_` expects `[1, 192, 192, 3]` Float32.
 */
bool HandTracker::detectPalm(const cv::Mat& rgb_frame, Detection& best_det, PipelineDebug* dbg) {
    const int orig_w = rgb_frame.cols;
    const int orig_h = rgb_frame.rows;

    float scale = std::min(static_cast<float>(kDetInputSize) / orig_w,
                           static_cast<float>(kDetInputSize) / orig_h);
    int new_w = static_cast<int>(std::round(orig_w * scale));
    int new_h = static_cast<int>(std::round(orig_h * scale));
    int pad_x = (kDetInputSize - new_w) / 2;
    int pad_y = (kDetInputSize - new_h) / 2;

    cv::Mat resized;
    cv::resize(rgb_frame, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

    cv::Mat padded = cv::Mat::zeros(kDetInputSize, kDetInputSize, CV_8UC3);
    resized.copyTo(padded(cv::Rect(pad_x, pad_y, new_w, new_h)));

    if (dbg && dbg->capture_enabled) {
        dbg->det_scale = scale;
        dbg->det_new_w = new_w;
        dbg->det_new_h = new_h;
        dbg->det_pad_x = pad_x;
        dbg->det_pad_y = pad_y;
        cv::cvtColor(padded, dbg->det_input_192_bgr, cv::COLOR_RGB2BGR);
        dbg->det_candidates_192.clear();
        dbg->raw_candidates_count = 0;
    }

    cv::Mat float_img;
    padded.convertTo(float_img, CV_32FC3, 1.0 / 255.0);

    float* input_data = det_interpreter_->typed_input_tensor<float>(0);
    std::memcpy(input_data, float_img.ptr<float>(),
                kDetInputSize * kDetInputSize * 3 * sizeof(float));

    if (det_interpreter_->Invoke() != kTfLiteOk) {
        return false;
    }

    const float* regressors = det_interpreter_->typed_output_tensor<float>(0);
    const float* scores = det_interpreter_->typed_output_tensor<float>(1);

    std::vector<Detection> candidates;
    for (int i = 0; i < kNumAnchors; ++i) {
        float score = sigmoid(scores[i]);
        if (score < detection_con_) {
            continue;
        }

        const float* reg = regressors + i * 18;
        const Anchor& anc = anchors_[i];

        float cx_norm = reg[0] / kDetInputSize + anc.x_center;
        float cy_norm = reg[1] / kDetInputSize + anc.y_center;
        float w_norm = reg[2] / kDetInputSize;
        float h_norm = reg[3] / kDetInputSize;

        Detection det;
        det.score = score;
        det.cx = (cx_norm * kDetInputSize - pad_x) / scale;
        det.cy = (cy_norm * kDetInputSize - pad_y) / scale;
        det.w = (w_norm * kDetInputSize) / scale;
        det.h = (h_norm * kDetInputSize) / scale;

        DebugDetection d192;
        if (dbg && dbg->capture_enabled) {
            d192.score = score;
            d192.cx = cx_norm * kDetInputSize;
            d192.cy = cy_norm * kDetInputSize;
            d192.w = w_norm * kDetInputSize;
            d192.h = h_norm * kDetInputSize;
            d192.anchor_idx = i;
            d192.anchor_192 = cv::Point2f(anc.x_center * kDetInputSize,
                                          anc.y_center * kDetInputSize);
        }

        for (int k = 0; k < 7; ++k) {
            float kx_norm = reg[4 + 2 * k] / kDetInputSize + anc.x_center;
            float ky_norm = reg[4 + 2 * k + 1] / kDetInputSize + anc.y_center;
            det.keypoints[k].x = (kx_norm * kDetInputSize - pad_x) / scale;
            det.keypoints[k].y = (ky_norm * kDetInputSize - pad_y) / scale;
            if (dbg && dbg->capture_enabled) {
                d192.keypoints[k].x = kx_norm * kDetInputSize;
                d192.keypoints[k].y = ky_norm * kDetInputSize;
            }
        }

        candidates.push_back(det);
        if (dbg && dbg->capture_enabled) {
            dbg->det_candidates_192.push_back(d192);
        }
    }

    if (dbg && dbg->capture_enabled) {
        dbg->raw_candidates_count = static_cast<int>(candidates.size());
    }

    if (candidates.empty()) {
        return false;
    }

    std::vector<Detection> merged = weightedNMS(candidates, 0.3f);
    best_det = merged[0];

    if (dbg && dbg->capture_enabled) {
        dbg->det_best_orig.score = best_det.score;
        dbg->det_best_orig.cx = best_det.cx;
        dbg->det_best_orig.cy = best_det.cy;
        dbg->det_best_orig.w = best_det.w;
        dbg->det_best_orig.h = best_det.h;

        dbg->det_best_192.score = best_det.score;
        dbg->det_best_192.cx = best_det.cx * scale + pad_x;
        dbg->det_best_192.cy = best_det.cy * scale + pad_y;
        dbg->det_best_192.w = best_det.w * scale;
        dbg->det_best_192.h = best_det.h * scale;

        for (int k = 0; k < 7; ++k) {
            dbg->det_best_orig.keypoints[k] = best_det.keypoints[k];
            dbg->det_best_192.keypoints[k].x = best_det.keypoints[k].x * scale + pad_x;
            dbg->det_best_192.keypoints[k].y = best_det.keypoints[k].y * scale + pad_y;
        }

        size_t top_idx = 0;
        for (size_t i = 1; i < dbg->det_candidates_192.size(); ++i) {
            if (dbg->det_candidates_192[i].score > dbg->det_candidates_192[top_idx].score) {
                top_idx = i;
            }
        }
        dbg->det_best_192.anchor_idx = dbg->det_candidates_192[top_idx].anchor_idx;
        dbg->det_best_192.anchor_192 = dbg->det_candidates_192[top_idx].anchor_192;
        dbg->det_best_orig.anchor_idx = dbg->det_best_192.anchor_idx;
        dbg->det_best_orig.anchor_192 = dbg->det_best_192.anchor_192;
    }

    return true;
}
/**
 * @brief Computes axis-aligned Intersection over Union (IoU) for two bounding boxes.
 *
 * Formula: IoU(A, B) = Area(A intersect B) / (Area(A) + Area(B) - Area(A intersect B))
 *
 * @param a First detection parameterized by center (cx, cy) and size (w, h).
 * @param b Second detection parameterized by center (cx, cy) and size (w, h).
 * @return IoU ratio in [0.0f, 1.0f], or `0.0f` when union area <= 0 (guards against 0/0 NaN).
 *
 * @pre Both boxes must have non-negative extents (`w >= 0`, `h >= 0`).
 */
float HandTracker::computeIoU(const Detection& a, const Detection& b) {
    // Convert center-size parameterization into top-left and bottom-right corners
    float a_x1 = a.cx - a.w * 0.5f, a_y1 = a.cy - a.h * 0.5f;
    float a_x2 = a.cx + a.w * 0.5f, a_y2 = a.cy + a.h * 0.5f;
    float b_x1 = b.cx - b.w * 0.5f, b_y1 = b.cy - b.h * 0.5f;
    float b_x2 = b.cx + b.w * 0.5f, b_y2 = b.cy + b.h * 0.5f;

    // Compute intersection rectangle coordinates
    float inter_x1 = std::max(a_x1, b_x1);
    float inter_y1 = std::max(a_y1, b_y1);
    float inter_x2 = std::min(a_x2, b_x2);
    float inter_y2 = std::min(a_y2, b_y2);

    // Clamp intersection dimensions to zero when boxes are disjoint
    float inter_w = std::max(0.0f, inter_x2 - inter_x1);
    float inter_h = std::max(0.0f, inter_y2 - inter_y1);
    float inter_area = inter_w * inter_h;

    // Compute union area and guard against division by zero for degenerate boxes
    float area_a = a.w * a.h;
    float area_b = b.w * b.h;
    float union_area = area_a + area_b - inter_area;
    return (union_area > 0.0f) ? (inter_area / union_area) : 0.0f;
}

/**
 * @brief Merges overlapping detections via BlazePalm-style Weighted NMS.
 *
 * Instead of discarding overlapping candidates, every cluster with `IoU(lead, cand) > iou_thresh`
 * is blended using confidence-weighted averaging across box coordinates and all 7 keypoints,
 * while preserving the peak confidence score of the cluster's lead candidate.
 *
 * @param detections Candidate detections; **sorted in-place** in descending `score` order.
 * @param iou_thresh IoU threshold for clustering overlapping detections (e.g., 0.3f).
 * @return Merged non-overlapping detections sorted by descending `score`.
 *
 * @note Time complexity: O(N^2) over N candidates above `detection_con_`.
 * @note Edge case: for a zero-area box (`w == 0` or `h == 0`), `computeIoU(i, i)` returns 0,
 *       leaving `total_score == 0` and zeroed coordinates; valid detections always have positive area.
 */
std::vector<HandTracker::Detection> HandTracker::weightedNMS(
    std::vector<Detection>& detections, float iou_thresh) {
    // Sort descending by confidence so each cluster forms around the highest-scoring remaining box
    std::sort(detections.begin(), detections.end(),
              [](const Detection& a, const Detection& b) { return a.score > b.score; });

    std::vector<bool> suppressed(detections.size(), false);
    std::vector<Detection> output;

    for (size_t i = 0; i < detections.size(); ++i) {
        if (suppressed[i]) continue;

        float total_score = 0.0f;
        Detection acc{};
        // Preserve the cluster leader's peak confidence score
        acc.score = detections[i].score;

        // Start at j = i so the lead box contributes its own weighted coordinates (for positive area and iou_thresh < 1)
        for (size_t j = i; j < detections.size(); ++j) {
            if (suppressed[j]) continue;
            if (computeIoU(detections[i], detections[j]) > iou_thresh) {
                suppressed[j] = true;
                float w = detections[j].score;
                total_score += w;
                acc.cx += detections[j].cx * w;
                acc.cy += detections[j].cy * w;
                acc.w += detections[j].w * w;
                acc.h += detections[j].h * w;
                for (int k = 0; k < 7; ++k) {
                    acc.keypoints[k].x += detections[j].keypoints[k].x * w;
                    acc.keypoints[k].y += detections[j].keypoints[k].y * w;
                }
            }
        }

        // Normalize weighted sums by total cluster weight, guarding against zero weight
        if (total_score > 0.0f) {
            acc.cx /= total_score;
            acc.cy /= total_score;
            acc.w /= total_score;
            acc.h /= total_score;
            for (int k = 0; k < 7; ++k) {
                acc.keypoints[k].x /= total_score;
                acc.keypoints[k].y /= total_score;
            }
        }
        output.push_back(acc);
    }
    return output;
}

/**
 * @brief Converts a palm detection into an oriented square ROI for the landmark model.
 *
 * Since the palm detector tightly bounds only the palm (excluding extended fingers):
 * 1. Computes the palm orientation angle from wrist (kp0) to middle MCP (kp2) in Cartesian
 *    Y-up coordinates, then sets `rotation = normalizeRadians(pi/2 - angle)` to orient fingers upward.
 * 2. Rotates the center shift `(0, -0.5 * h)` along the hand axis to encompass the fingers.
 * 3. Expands the square side length to `2.6 * max(w, h)`.
 *
 * @param det   Decoded palm detection in original frame pixels.
 * @param img_w Original frame width in pixels (unused; reserved for future boundary clamping).
 * @param img_h Original frame height in pixels (unused; reserved for future boundary clamping).
 * @return Valid `Roi` (`valid == true`) in original frame pixel coordinates.
 *
 * @note Edge case: if `kp0 == kp2`, `atan2(0, 0)` evaluates to 0 (well-defined in IEEE-754), yielding `rotation = pi/2`.
 */
HandTracker::Roi HandTracker::detectionToRoi(const Detection& det, int /*img_w*/, int /*img_h*/) const {
    // Compute rotation angle from wrist center (kp0) to middle finger MCP (kp2)
    const cv::Point2f& wrist = det.keypoints[0];
    const cv::Point2f& middle_mcp = det.keypoints[2];

    // Negate delta-Y to convert image coordinates (Y down) to Cartesian (Y up) for atan2
    float angle = std::atan2(-(middle_mcp.y - wrist.y), middle_mcp.x - wrist.x);
    // Target upright orientation is pi/2; difference gives the rotation needed to align the crop
    float rotation = normalizeRadians(static_cast<float>(M_PI * 0.5) - angle);

    // Shift center forward along the hand axis (-0.5*h toward fingertips) and scale box by 2.6x
    const float shift_x = 0.0f;
    const float shift_y = -0.5f;
    const float scale = 2.6f;

    Roi roi;
    roi.rotation = rotation;
    // Apply 2D rotation matrix to the local shift vector (det.w * shift_x, det.h * shift_y)
    roi.cx = det.cx + (det.w * shift_x * std::cos(rotation) - det.h * shift_y * std::sin(rotation));
    roi.cy = det.cy + (det.w * shift_x * std::sin(rotation) + det.h * shift_y * std::cos(rotation));
    // Square ROI large enough to enclose fully extended fingers
    roi.size = std::max(det.w, det.h) * scale;
    roi.valid = true;
    return roi;
}

/**
 * @brief Computes a stabilized tracking ROI for the next frame from 21 predicted landmarks.
 *
 * Derives a stable hand axis from wrist (0) to the centroid of the index/middle/ring MCP joints (5, 9, 13),
 * rotates all 21 landmarks by `-rotation` into the upright local frame to obtain a tight oriented
 * bounding box, projects its center back to image coordinates, shifts it by `-0.1 * box_h` toward
 * the fingertips, and scales the square side by `2.0x` for inter-frame motion margin.
 *
 * @param lms Vector of 21 landmarks (`lms.size() >= 21`) in original frame pixels.
 * @return Valid `Roi` for tracking on the next frame without re-running `detectPalm`.
 *
 * @pre `lms.size() >= 21` with finite coordinates within +-1e9.
 */
HandTracker::Roi HandTracker::landmarksToRoi(const std::vector<cv::Point2f>& lms) const {
    // Derive next-frame ROI from existing 21 landmarks to bypass the palm detector
    const cv::Point2f& wrist = lms[0];
    const cv::Point2f& index_mcp = lms[5];
    const cv::Point2f& middle_mcp = lms[9];
    const cv::Point2f& ring_mcp = lms[13];

    // Average of index, middle, and ring knuckles provides a stable axis even as fingers curl
    cv::Point2f palm_top = (index_mcp + middle_mcp + ring_mcp) * (1.0f / 3.0f);
    // Compute hand axis angle in Cartesian Y-up coordinates and offset from upright (pi/2)
    float angle = std::atan2(-(palm_top.y - wrist.y), palm_top.x - wrist.x);
    float rotation = normalizeRadians(static_cast<float>(M_PI * 0.5) - angle);

    // Inverse rotation (-rotation) transforms landmarks into the hand-aligned local frame
    float cos_r = std::cos(-rotation);
    float sin_r = std::sin(-rotation);

    // Find tight axis-aligned bounds inside the hand-aligned coordinate frame
    float min_x = 1e9f, max_x = -1e9f;
    float min_y = 1e9f, max_y = -1e9f;
    for (const auto& pt : lms) {
        float rx = pt.x * cos_r - pt.y * sin_r;
        float ry = pt.x * sin_r + pt.y * cos_r;
        min_x = std::min(min_x, rx);
        max_x = std::max(max_x, rx);
        min_y = std::min(min_y, ry);
        max_y = std::max(max_y, ry);
    }

    // Center and extents of the oriented bounding box in local hand coordinates
    float axis_cx = (min_x + max_x) * 0.5f;
    float axis_cy = (min_y + max_y) * 0.5f;
    float box_w = max_x - min_x;
    float box_h = max_y - min_y;

    // Forward rotation (+rotation) maps the local box center back to image pixel coordinates
    float inv_cos = std::cos(rotation);
    float inv_sin = std::sin(rotation);

    Roi roi;
    roi.rotation = rotation;
    roi.cx = axis_cx * inv_cos - axis_cy * inv_sin;
    roi.cy = axis_cx * inv_sin + axis_cy * inv_cos;
    // Apply a 10% upward shift along the hand axis (0, -0.1 * box_h) rotated by +rotation
    roi.cx += -box_h * (-0.1f) * inv_sin;
    roi.cy += box_h * (-0.1f) * inv_cos;
    // Scale side length by 2.0x to accommodate inter-frame hand movement
    roi.size = std::max(box_w, box_h) * 2.0f;
    roi.valid = true;
    return roi;
}

/**
 * @brief Extracts an oriented 224x224 ROI crop, infers 21 landmarks, and maps them back to image space.
 *
 * Execution steps:
 * 1. Computes 3 corners (TL, TR, BL) of the rotated ROI square in source pixels and solves the affine matrix to 224x224.
 * 2. Warps with bilinear interpolation and zero border padding, then normalizes to [0.0, 1.0].
 * 3. Invokes `lm_interpreter_` and rejects frames below `tracking_con_`.
 * 4. Projects `(lx, ly)` back to original image pixels via the inverse affine matrix `inv_affine` (`CV_64F`):
 *    x_orig = m00 * lx + m01 * ly + m02,  y_orig = m10 * lx + m11 * ly + m12
 *
 * @param rgb_frame Non-empty input image in `CV_8UC3` RGB order.
 * @param roi       Valid oriented ROI (`roi.valid == true` and `roi.size > 0`).
 * @param out_lms   Output 21 2D landmarks in `rgb_frame` pixel space (relative z depth is discarded).
 * @param out_score Hand presence score from landmark output tensor 1.
 * @return `true` if inference succeeded and `out_score >= tracking_con_`.
 *
 * @pre `roi.size > 0` (otherwise the 3 source points collapse and the affine matrix is singular);
 *      model input is `[1, 224, 224, 3]` Float32 with `[1, 63]` and `[1, 1]` Float32 outputs.
 * @note Output tensor 1 of `hand_landmarks_detector.tflite` is assumed to already be a probability
 *       in [0, 1] rather than a raw logit (unlike `detectPalm`, which applies `sigmoid`).
 */
bool HandTracker::predictLandmarks(const cv::Mat& rgb_frame, const Roi& roi,
                                   std::vector<cv::Point2f>& out_lms, float& out_score,
                                   PipelineDebug* dbg) {
    float hs = roi.size * 0.5f;
    float cos_r = std::cos(roi.rotation);
    float sin_r = std::sin(roi.rotation);

    cv::Point2f src_pts[3] = {
        {roi.cx + (-hs * cos_r - (-hs) * sin_r), roi.cy + (-hs * sin_r + (-hs) * cos_r)},
        {roi.cx + ( hs * cos_r - (-hs) * sin_r), roi.cy + ( hs * sin_r + (-hs) * cos_r)},
        {roi.cx + (-hs * cos_r - ( hs) * sin_r), roi.cy + (-hs * sin_r + ( hs) * cos_r)}
    };

    cv::Point2f dst_pts[3] = {
        {0.0f, 0.0f},
        {static_cast<float>(kLmInputSize), 0.0f},
        {0.0f, static_cast<float>(kLmInputSize)}
    };

    cv::Mat affine = cv::getAffineTransform(src_pts, dst_pts);
    cv::Mat crop;
    cv::warpAffine(rgb_frame, crop, affine, cv::Size(kLmInputSize, kLmInputSize),
                   cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

    if (dbg && dbg->capture_enabled) {
        for (int i = 0; i < 3; ++i) {
            dbg->src_pts[i] = src_pts[i];
            dbg->dst_pts[i] = dst_pts[i];
        }
        dbg->affine_mat = affine.clone();
        cv::cvtColor(crop, dbg->lm_input_224_bgr, cv::COLOR_RGB2BGR);
    }

    cv::Mat float_crop;
    crop.convertTo(float_crop, CV_32FC3, 1.0 / 255.0);

    float* input_data = lm_interpreter_->typed_input_tensor<float>(0);
    std::memcpy(input_data, float_crop.ptr<float>(),
                kLmInputSize * kLmInputSize * 3 * sizeof(float));

    if (lm_interpreter_->Invoke() != kTfLiteOk) {
        return false;
    }

    const float* raw_lms = lm_interpreter_->typed_output_tensor<float>(0);
    const float* presence = lm_interpreter_->typed_output_tensor<float>(1);

    out_score = presence[0];
    if (dbg && dbg->capture_enabled) {
        dbg->lm_presence_score = out_score;
    }

    if (out_score < tracking_con_) {
        return false;
    }

    cv::Mat inv_affine = cv::getAffineTransform(dst_pts, src_pts);
    const double m00 = inv_affine.at<double>(0, 0);
    const double m01 = inv_affine.at<double>(0, 1);
    const double m02 = inv_affine.at<double>(0, 2);
    const double m10 = inv_affine.at<double>(1, 0);
    const double m11 = inv_affine.at<double>(1, 1);
    const double m12 = inv_affine.at<double>(1, 2);

    float max_val = 0.0f;
    for (int i = 0; i < kNumLandmarks * 3; ++i) {
        max_val = std::max(max_val, std::abs(raw_lms[i]));
    }
    float coord_scale = (max_val <= 2.0f) ? static_cast<float>(kLmInputSize) : 1.0f;

    out_lms.resize(kNumLandmarks);
    if (dbg && dbg->capture_enabled) {
        dbg->inv_affine_mat = inv_affine.clone();
        dbg->lm_coord_scale = coord_scale;
        dbg->lm_224.resize(kNumLandmarks);
        dbg->lm_z_raw.resize(kNumLandmarks);
        dbg->lm_orig_f.resize(kNumLandmarks);
    }

    for (int i = 0; i < kNumLandmarks; ++i) {
        double lx = static_cast<double>(raw_lms[i * 3] * coord_scale);
        double ly = static_cast<double>(raw_lms[i * 3 + 1] * coord_scale);

        float orig_x = static_cast<float>(m00 * lx + m01 * ly + m02);
        float orig_y = static_cast<float>(m10 * lx + m11 * ly + m12);
        out_lms[i] = cv::Point2f(orig_x, orig_y);

        if (dbg && dbg->capture_enabled) {
            dbg->lm_224[i] = cv::Point2f(static_cast<float>(lx), static_cast<float>(ly));
            dbg->lm_z_raw[i] = raw_lms[i * 3 + 2];
            dbg->lm_orig_f[i] = out_lms[i];
        }
    }

    return true;
}

/**
 * @brief Classifies handedness and counts raised fingers from 21 integer pixel landmarks.
 *
 * Heuristic rules (assuming an approximately upright palm facing the camera):
 * - Handedness: `lms[5].x > lms[17].x` (index MCP right of pinky MCP) -> `"Right"`, else `"Left"`.
 * - Thumb: for `"Right"`, tip (4) is right of IP (3); for `"Left"`, tip (4) is left of IP (3).
 * - Remaining 4 fingers: tip (`8, 12, 16, 20`) is above or level with PIP (`6, 10, 14, 18`), i.e., `tip.y <= pip.y`.
 *
 * @param lms           Vector of 21 integer pixel landmarks (`lms.size() >= 21`) in image space (Y down).
 * @param out_hand_type Output string assigned `"Right"` or `"Left"`.
 * @return Raised finger count in [0, 5].
 *
 * @note Heuristic limitation: assumes an upright, non-mirrored view; rotating the hand 180 deg
 *       or flipping between palm and dorsum reverses the horizontal/vertical comparisons.
 */
int HandTracker::countFingers(const std::vector<cv::Point>& lms,
                              std::string& out_hand_type,
                              std::string& out_mask) const {
    out_mask = "00000";

    // ציר אורך מקומי של כף היד: משורש כף היד (0) למרכז מפרקי 5, 9, 13
    float palm_top_x = (lms[5].x + lms[9].x + lms[13].x) / 3.0f;
    float palm_top_y = (lms[5].y + lms[9].y + lms[13].y) / 3.0f;
    float ax = palm_top_x - static_cast<float>(lms[0].x);
    float ay = palm_top_y - static_cast<float>(lms[0].y);
    float axis_len = std::hypot(ax, ay);

    float palm_dx = static_cast<float>(lms[5].x - lms[17].x);
    float palm_dy = static_cast<float>(lms[5].y - lms[17].y);
    float palm_w = std::hypot(palm_dx, palm_dy);

    if (axis_len < 1e-4f || palm_w < 1e-4f) {
        out_hand_type = "Left";
        return 0;
    }

    // וקטור יחידה כלפי מעלה לאורך כף היד
    float ux = ax / axis_len;
    float uy = ay / axis_len;

    // זיהוי יד ימין/שמאל עמיד לסיבוב דו-ממדי באמצעות מכפלה וקטורית (v5 x v17)
    float v5x = static_cast<float>(lms[5].x - lms[0].x);
    float v5y = static_cast<float>(lms[5].y - lms[0].y);
    float v17x = static_cast<float>(lms[17].x - lms[0].x);
    float v17y = static_cast<float>(lms[17].y - lms[0].y);
    float cross = v5x * v17y - v5y * v17x;
    bool is_right = (cross < 0.0f);
    out_hand_type = is_right ? "Right" : "Left";

    // וקטור יחידה ניצב המצביע מצד הזרת החוצה לכיוון האגודל
    float px = is_right ? -uy : uy;
    float py = is_right ? ux : -ux;

    int count = 0;

    // בדיקת אגודל: היטל מקומי החוצה + מרחק אוקלידי גדול יותר מבסיס הזרת (17)
    float thumb_out = static_cast<float>(lms[4].x - lms[3].x) * px +
                      static_cast<float>(lms[4].y - lms[3].y) * py;
    float thumb_margin = std::max(4.0f, palm_w * 0.15f);

    float d4_17 = std::hypot(static_cast<float>(lms[4].x - lms[17].x),
                             static_cast<float>(lms[4].y - lms[17].y));
    float d3_17 = std::hypot(static_cast<float>(lms[3].x - lms[17].x),
                             static_cast<float>(lms[3].y - lms[17].y));

    if (thumb_out > thumb_margin && d4_17 > d3_17 * 1.05f) {
        out_mask[0] = '1';
        count++;
    }

    // בדיקת 4 האצבעות האחרות לאורך הציר המקומי u (עמיד לסיבוב היד)
    const int pip_indices[4] = {6, 10, 14, 18};
    const int tip_indices[4] = {8, 12, 16, 20};

    for (int i = 0; i < 4; ++i) {
        float du = static_cast<float>(lms[tip_indices[i]].x - lms[pip_indices[i]].x) * ux +
                   static_cast<float>(lms[tip_indices[i]].y - lms[pip_indices[i]].y) * uy;
        if (du >= 0.0f) {
            out_mask[i + 1] = '1';
            count++;
        }
    }

    return count;
}
/**
 * @brief Executes the full hand detection/tracking state machine on a single BGR frame.
 *
 * State transitions:
 * 1. Converts input frame from BGR to RGB (expected by MediaPipe TFLite models).
 * 2. If `prev_roi_.valid == true`: runs `predictLandmarks` directly to skip palm detection.
 * 3. If no cached ROI exists or tracking fails: invalidates `prev_roi_.valid`, falls back to
 *    `detectPalm` -> `detectionToRoi`, and retries `predictLandmarks` on the current frame.
 * 4. On success: updates `prev_roi_` from predicted landmarks, rounds points to integers, and counts fingers.
 *
 * @param bgr_frame  Non-empty input frame in `CV_8UC3` BGR format.
 * @param out_result Output struct populated only when this method returns `true`.
 * @return `true` if a valid hand was detected/tracked, `false` if detection and fallback both failed.
 *
 * @pre `!bgr_frame.empty()` in `CV_8UC3`; single-threaded access only (not thread-safe).
 * @post On `true`, `prev_roi_.valid == true` and `out_result.landmarks.size() == 21`.
 */
bool HandTracker::process(const cv::Mat& bgr_frame, HandResult& out_result, PipelineDebug* dbg) {
    const bool capture = (dbg && dbg->capture_enabled);
    if (capture) {
        *dbg = PipelineDebug{};
        dbg->capture_enabled = true;
        dbg->orig_bgr = bgr_frame.clone();
    }

    cv::Mat rgb_frame;
    cv::cvtColor(bgr_frame, rgb_frame, cv::COLOR_BGR2RGB);

    const bool had_prev_roi = prev_roi_.valid;
    Roi roi = prev_roi_;
    if (!roi.valid) {
        if (capture) {
            dbg->used_detector = true;
        }
        Detection det;
        if (!detectPalm(rgb_frame, det, dbg)) {
            return false;
        }
        if (capture) {
            dbg->det_succeeded = true;
        }
        roi = detectionToRoi(det, rgb_frame.cols, rgb_frame.rows);
    }

    if (capture) {
        dbg->active_roi = {roi.cx, roi.cy, roi.size, roi.rotation, roi.valid};
    }

    std::vector<cv::Point2f> lms_f;
    float presence_score = 0.0f;
    if (!predictLandmarks(rgb_frame, roi, lms_f, presence_score, dbg)) {
        if (capture && had_prev_roi) {
            dbg->tracking_fallback = true;
            dbg->failed_prev_roi = {prev_roi_.cx, prev_roi_.cy, prev_roi_.size, prev_roi_.rotation, prev_roi_.valid};
            dbg->lm_failed_score = presence_score;
        }
        prev_roi_.valid = false;
        if (capture) {
            dbg->used_detector = true;
        }
        Detection det;
        if (!detectPalm(rgb_frame, det, dbg)) {
            return false;
        }
        if (capture) {
            dbg->det_succeeded = true;
        }
        roi = detectionToRoi(det, rgb_frame.cols, rgb_frame.rows);
        if (capture) {
            dbg->active_roi = {roi.cx, roi.cy, roi.size, roi.rotation, roi.valid};
        }
        if (!predictLandmarks(rgb_frame, roi, lms_f, presence_score, dbg)) {
            return false;
        }
    }

    if (capture) {
        dbg->lm_succeeded = true;
    }

    prev_roi_ = landmarksToRoi(lms_f);
    if (capture) {
        dbg->next_roi = {prev_roi_.cx, prev_roi_.cy, prev_roi_.size, prev_roi_.rotation, prev_roi_.valid};
    }

    out_result.landmarks.resize(kNumLandmarks);
    for (int i = 0; i < kNumLandmarks; ++i) {
        out_result.landmarks[i] = cv::Point(
            static_cast<int>(std::round(lms_f[i].x)),
            static_cast<int>(std::round(lms_f[i].y))
        );
    }

    out_result.raised_fingers = countFingers(out_result.landmarks, out_result.hand_type, out_result.finger_mask);
    if (capture) {
        dbg->hand_type = out_result.hand_type;
        dbg->finger_mask = out_result.finger_mask;
        dbg->raised_fingers = out_result.raised_fingers;
    }
    return true;
}