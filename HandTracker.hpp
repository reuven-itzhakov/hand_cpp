#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>
#include <tensorflow/lite/interpreter.h>
#include <tensorflow/lite/kernels/register.h>
#include <tensorflow/lite/model.h>

/**
 * @brief Hand detection and tracking result for a single video frame.
 *
 * All landmark coordinates are reported in the original input frame's pixel
 * coordinate space (X right, Y down), rounded to the nearest integer.
 */
struct HandResult {
    std::vector<cv::Point> landmarks; // 21 MediaPipe hand landmarks (indices 0..20) in original frame pixels
    std::string hand_type;            // Estimated handedness: "Right" or "Left" (assumes upright hand)
    int raised_fingers = 0;           // Count of raised fingers in [0, 5]
    std::string finger_mask;          // "00000".."11111" (thumb, index, middle, ring, pinky)
};

struct RoiInfo {
    float cx = 0.0f;
    float cy = 0.0f;
    float size = 0.0f;
    float rotation = 0.0f;
    bool valid = false;
};

struct DebugDetection {
    float score = 0.0f;
    float cx = 0.0f, cy = 0.0f, w = 0.0f, h = 0.0f;
    cv::Point2f keypoints[7];
    int anchor_idx = -1;
    cv::Point2f anchor_192;
};

struct PipelineDebug {
    bool capture_enabled = false;

    cv::Mat orig_bgr;

    bool used_detector = false;
    bool tracking_fallback = false;
    bool det_succeeded = false;
    bool lm_succeeded = false;

    float det_scale = 0.0f;
    int det_new_w = 0, det_new_h = 0;
    int det_pad_x = 0, det_pad_y = 0;
    cv::Mat det_input_192_bgr;
    std::vector<DebugDetection> det_candidates_192;
    DebugDetection det_best_192;
    DebugDetection det_best_orig;
    int raw_candidates_count = 0;

    RoiInfo failed_prev_roi;
    RoiInfo active_roi;
    RoiInfo next_roi;
    cv::Point2f src_pts[3];
    cv::Point2f dst_pts[3];
    cv::Mat affine_mat;     // 2x3 (CV_64F): orig -> 224
    cv::Mat inv_affine_mat; // 2x3 (CV_64F): 224 -> orig

    cv::Mat lm_input_224_bgr;
    float lm_presence_score = 0.0f;
    float lm_failed_score = 0.0f;
    float lm_coord_scale = 1.0f;
    std::vector<cv::Point2f> lm_224;
    std::vector<float> lm_z_raw;
    std::vector<cv::Point2f> lm_orig_f;

    std::string hand_type;
    std::string finger_mask;
    int raised_fingers = -1;
};

/**
 * @brief Two-stage TensorFlow Lite hand detection and tracking engine (MediaPipe models).
 *
 * @par Architecture and Data Flow:
 * 1. Initial detection (`detectPalm`): Runs the Palm Detector model on a 192x192
 *    letterboxed RGB image and decodes 2016 SSD anchors followed by Weighted NMS.
 * 2. Landmark regression (`predictLandmarks`): Extracts an oriented square 224x224
 *    ROI crop via affine warp and infers 21 hand landmarks plus a hand presence score.
 * 3. Inter-frame tracking (`landmarksToRoi`): Reuses the ROI derived from the previous
 *    frame (`prev_roi_`) to skip the expensive palm detector, falling back to full
 *    palm detection on the current frame if tracking is lost.
 *
 * @note Thread safety: This class is NOT thread-safe; `process()` mutates `prev_roi_`
 *       and writes directly to the TFLite interpreters' shared input/output tensor arenas.
 * @note Memory lifetime invariant: Member declaration order is critical — `det_model_` and
 *       `lm_model_` must be declared before `det_interpreter_` and `lm_interpreter_` so that
 *       reverse-order destruction tears down interpreters before their backing FlatBuffers.
 */
class HandTracker {
public:
    /**
     * @brief Constructs the tracker, loads TFLite models, and pre-allocates interpreter tensors.
     *
     * @param detector_model_path Path to the palm detector FlatBuffer (`hand_detector.tflite`).
     * @param landmark_model_path Path to the hand landmarks FlatBuffer (`hand_landmarks_detector.tflite`).
     * @param detection_con       Minimum post-sigmoid palm detection confidence threshold in [0.0, 1.0].
     * @param tracking_con        Minimum landmark presence score to maintain tracking in [0.0, 1.0].
     * @param num_threads         Number of CPU threads for TFLite inference (default: 4, tuned for RPi 5).
     *
     * @pre Models must be Float32 with matching MediaPipe tensor shapes:
     *      Detector: input `[1, 192, 192, 3]`, outputs `[1, 2016, 18]` and `[1, 2016, 1]`.
     *      Landmarks: input `[1, 224, 224, 3]`, outputs `[1, 63]` and `[1, 1]`.
     * @post Both interpreters have allocated tensors (`AllocateTensors()` succeeded), `anchors_`
     *       holds 2016 normalized anchors, and `prev_roi_.valid == false`.
     * @throws std::runtime_error if model loading, interpreter creation, or tensor allocation fails.
     */
    HandTracker(const std::string& detector_model_path,
                const std::string& landmark_model_path,
                float detection_con = 0.65f,
                float tracking_con = 0.50f,
                int num_threads = 4);

    /**
     * @brief Runs the full detection/tracking pipeline on a single BGR frame.
     *
     * @param bgr_frame  Non-empty input image in OpenCV `CV_8UC3` BGR format.
     * @param out_result Output struct populated only when this method returns `true`.
     *                   When `false` is returned, any previous contents of `out_result` are left untouched.
     * @return `true` if a hand was tracked/detected above `tracking_con_`, otherwise `false`.
     *
     * @pre `!bgr_frame.empty()` and `bgr_frame.type() == CV_8UC3` (3-channel BGR).
     * @post On `true`, `prev_roi_` is updated for the next frame and `out_result.landmarks`
     *       contains 21 points. On tracking loss followed by failed re-detection, `prev_roi_.valid` is `false`.
     */
    bool process(const cv::Mat& bgr_frame, HandResult& out_result, PipelineDebug* dbg = nullptr);
    void resetTracking() { prev_roi_.valid = false; }
    bool hasPrevRoi() const noexcept { return prev_roi_.valid; }
    
private:
    /**
     * @brief Normalized SSD anchor center in the palm detector's 192x192 input space.
     */
    struct Anchor {
        float x_center; // Normalized X center in [0.0, 1.0] across the 192x192 grid
        float y_center; // Normalized Y center in [0.0, 1.0] across the 192x192 grid
    };

    /**
     * @brief Decoded palm detection bounding box and keypoints in original frame pixels.
     */
    struct Detection {
        float score;              // Post-sigmoid detection confidence in [0.0, 1.0]
        float cx, cy, w, h;       // Bounding box center (cx, cy) and size (w, h) in original image pixels
        cv::Point2f keypoints[7]; // 7 palm keypoints in original pixels; 0: wrist, 2: middle finger MCP
    };

    /**
     * @brief Oriented square region of interest (ROI) in original frame pixel coordinates.
     */
    struct Roi {
        float cx, cy;       // ROI square center in original image pixels
        float size;         // Square side length in pixels (must be > 0 to avoid singular affine warp)
        float rotation;     // Rotation in radians within [-pi, pi); 0 aligns hand axis upright (-Y_img)
        bool valid = false; // Tracking cache validity flag carried across consecutive frames
    };

    /**
     * @brief Precomputes the 2016 SSD anchors matching the Palm Detector feature maps.
     * @post `anchors_.size() == 2016` (1152 from 24x24 grid + 864 from 12x12 grid).
     */
    void generateAnchors();

    /**
     * @brief Runs full-frame palm detection on an RGB image and returns the top merged candidate.
     *
     * @param rgb_frame Non-empty input image in `CV_8UC3` RGB order.
     * @param best_det  Output top-scoring detection in `rgb_frame` pixels after Weighted NMS.
     * @return `true` if inference succeeded and at least one anchor exceeded `detection_con_`.
     */
    bool detectPalm(const cv::Mat& rgb_frame, Detection& best_det, PipelineDebug* dbg = nullptr);

    /**
     * @brief Converts a palm detection (box + keypoints) into an expanded, oriented ROI crop.
     *
     * @param det   Decoded palm detection in original frame pixel coordinates.
     * @param img_w Original frame width in pixels (reserved for bounds clamping; currently unused).
     * @param img_h Original frame height in pixels (reserved for bounds clamping; currently unused).
     * @return Valid `Roi` scaled by 2.6x, shifted along the hand axis, and oriented via kp0 -> kp2.
     */
    Roi detectionToRoi(const Detection& det, int img_w, int img_h) const;

    /**
     * @brief Computes the next frame's tracking ROI from the current frame's 21 landmarks.
     *
     * @param lms Vector of 21 landmarks (`lms.size() >= 21`) in original frame pixel coordinates.
     * @return Valid `Roi` aligned to the hand axis and scaled by 2.0x for inter-frame motion margin.
     */
    Roi landmarksToRoi(const std::vector<cv::Point2f>& lms) const;

    /**
     * @brief Warps the oriented ROI to 224x224, runs landmark inference, and projects back to image space.
     *
     * @param rgb_frame Input image in `CV_8UC3` RGB order.
     * @param roi       Valid ROI (`roi.valid == true`, `roi.size > 0`).
     * @param out_lms   Output vector receiving 21 landmarks in `rgb_frame` pixel coordinates.
     * @param out_score Raw hand presence score reported by the landmark model (compared against `tracking_con_`).
     * @return `true` if inference succeeded and `out_score >= tracking_con_`.
     */
    bool predictLandmarks(const cv::Mat& rgb_frame, const Roi& roi,
                          std::vector<cv::Point2f>& out_lms, float& out_score,
                          PipelineDebug* dbg = nullptr);

    /**
     * @brief Classifies handedness and counts raised fingers from 21 pixel landmarks.
     *
     * @param lms           Vector of 21 integer pixel landmarks (`lms.size() >= 21`) for an upright hand.
     * @param out_hand_type Output string set to `"Right"` or `"Left"`.
     * @return Number of raised fingers in [0, 5].
     */
    int countFingers(const std::vector<cv::Point>& lms,
                     std::string& out_hand_type,
                     std::string& out_mask) const;

    /**
     * @brief Computes axis-aligned Intersection-over-Union (IoU) between two detections.
     *
     * @param a First detection box (requires `w >= 0`, `h >= 0`).
     * @param b Second detection box (requires `w >= 0`, `h >= 0`).
     * @return IoU in [0.0, 1.0], or `0.0f` when union area is zero.
     */
    static float computeIoU(const Detection& a, const Detection& b);

    /**
     * @brief Merges overlapping detections via confidence-weighted Non-Maximum Suppression.
     *
     * @param detections Candidate vector; sorted in-place in descending order of `score`.
     * @param iou_thresh IoU threshold above which candidates are merged into one cluster.
     * @return Merged non-overlapping detections ordered by descending `score`.
     */
    static std::vector<Detection> weightedNMS(std::vector<Detection>& detections, float iou_thresh);

    float detection_con_; // Minimum confidence threshold for initial palm detection
    float tracking_con_;  // Minimum presence score to keep landmark tracking without re-detection

    // Invariant: Keep Model declared before Interpreter so destruction destroys Interpreter first
    std::unique_ptr<tflite::FlatBufferModel> det_model_;   // Palm detector FlatBuffer (backs det_interpreter_)
    std::unique_ptr<tflite::Interpreter> det_interpreter_; // TFLite interpreter for palm detection (not thread-safe)

    std::unique_ptr<tflite::FlatBufferModel> lm_model_;    // Hand landmark FlatBuffer (backs lm_interpreter_)
    std::unique_ptr<tflite::Interpreter> lm_interpreter_;  // TFLite interpreter for 21 landmarks (not thread-safe)

    std::vector<Anchor> anchors_; // Static array of 2016 normalized anchors computed once in constructor
    Roi prev_roi_;                // Cached ROI from previous frame for fast inter-frame tracking
};