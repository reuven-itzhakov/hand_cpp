#include "HandTracker.hpp"
#include "Max7219.hpp"
#include "PipelineVisualizer.hpp"
#include "SignalHandler.hpp"

#include <iostream>
#include <sched.h>
#include <string>
#include <thread>

namespace {
constexpr int kCaptureWidth = 320;
constexpr int kCaptureHeight = 240;
constexpr int kDebounceFrames = 2;
} // namespace

int main(int argc, char* argv[]) {
    std::string image_path;
    std::string out_dir = "flow_output";
    int save_every = 30;
    int max_snapshots = 12;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--image" && i + 1 < argc) {
            image_path = argv[++i];
        } else if (arg == "--out" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (arg == "--every" && i + 1 < argc) {
            save_every = std::stoi(argv[++i]);
        } else if (arg == "--max" && i + 1 < argc) {
            max_snapshots = std::stoi(argv[++i]);
        }
    }

    try {
        // Single-image mode: generate full flow for a specific image file
        if (!image_path.empty()) {
            HandTracker tracker("hand_detector.tflite", "hand_landmarks_detector.tflite", 0.65f, 0.50f, 1);
            cv::Mat img = cv::imread(image_path);
            if (img.empty()) {
                std::cerr << "ERROR: Failed to load image: " << image_path << "\n";
                return 1;
            }
            tracker.resetTracking();
            PipelineDebug dbg;
            dbg.capture_enabled = true;
            HandResult result;
            bool detected = tracker.process(img, result, &dbg);
            std::string dir = savePipelineSnapshot(out_dir, detected ? "image_ok" : "image_fail", 0, dbg);
            if (!dir.empty()) {
                std::cout << "Saved flow snapshot to: " << dir << "\n";
            }
            if (detected) {
                std::cout << "Hand: " << result.hand_type
                          << " | Count: " << result.raised_fingers
                          << " | Mask: " << result.finger_mask << "\n";
            } else {
                std::cout << "No hand detected in image (saved partial flow for inspection).\n";
            }
            return 0;
        }

        // Live camera mode
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(3, &cpuset);
        if (sched_setaffinity(0, sizeof(cpu_set_t), &cpuset) != 0) {
            std::cerr << "Warning: Failed to set CPU affinity\n";
        }

        SignalHandler signal_handler;
        HandTracker tracker("hand_detector.tflite", "hand_landmarks_detector.tflite", 0.65f, 0.50f, 1);
        Max7219 display("/dev/spidev0.0", 1000000);
        display.showDash();

        cv::VideoCapture cap(0, cv::CAP_V4L2);
        cap.set(cv::CAP_PROP_FRAME_WIDTH, kCaptureWidth);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, kCaptureHeight);
        cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('Y', 'U', 'Y', 'V'));

        if (!cap.isOpened()) {
            std::cerr << "CRITICAL ERROR: OpenCV cannot open /dev/video0\n";
            return 1;
        }

        std::cout << "Flow visualization started (" << kCaptureWidth << "x" << kCaptureHeight
                  << ", out: " << out_dir << ", every: " << save_every
                  << ", max: " << max_snapshots << "). Press Ctrl+C to exit.\n";

        cv::Mat frame;
        HandResult result;
        int displayed_state = -2;
        int candidate_state = -2;
        int stable_frames = 0;

        size_t frame_idx = 0;
        int saved_count = 0;
        bool saved_first_detect = false;
        bool saved_first_track = false;
        bool saved_first_fallback = false;

        while (signal_handler.shouldRun()) {
            if (!cap.read(frame) || frame.empty()) {
                if (!signal_handler.shouldRun()) {
                    break;
                }
                std::cerr << "ERROR: Empty frame received from camera! Retrying...\n";
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                continue;
            }

            const bool was_tracking = tracker.hasPrevRoi();
            const bool want_event = (!saved_first_detect && !was_tracking) ||
                                    (!saved_first_track && was_tracking) ||
                                    (!saved_first_fallback && was_tracking);
            const bool want_periodic = (save_every > 0) &&
                                       (frame_idx % static_cast<size_t>(save_every) == 0);

            PipelineDebug dbg;
            dbg.capture_enabled = (saved_count < max_snapshots) && (want_event || want_periodic);

            bool detected = tracker.process(frame, result, &dbg);
            int current_state = detected ? result.raised_fingers : -1;

            if (detected && dbg.capture_enabled) {
                std::string tag;
                if (dbg.tracking_fallback && !saved_first_fallback) {
                    tag = "fallback";
                    saved_first_fallback = true;
                } else if (dbg.used_detector && !saved_first_detect) {
                    tag = "detect";
                    saved_first_detect = true;
                } else if (!dbg.used_detector && !saved_first_track) {
                    tag = "track";
                    saved_first_track = true;
                } else if (want_periodic) {
                    tag = dbg.tracking_fallback ? "periodic_fallback"
                        : (dbg.used_detector ? "periodic_detect" : "periodic_track");
                }

                if (!tag.empty()) {
                    std::string dir = savePipelineSnapshot(out_dir, tag, frame_idx, dbg);
                    if (!dir.empty()) {
                        saved_count++;
                        std::cout << "[" << saved_count << "/" << max_snapshots
                                  << "] Saved " << tag << " flow -> " << dir << "\n";
                    }
                }
            }

            if (current_state == candidate_state) {
                stable_frames++;
            } else {
                candidate_state = current_state;
                stable_frames = 1;
            }

            if (stable_frames >= kDebounceFrames && candidate_state != displayed_state) {
                displayed_state = candidate_state;
                if (displayed_state >= 0) {
                    display.showDigit(displayed_state);
                } else {
                    display.showDash();
                }
            }

            frame_idx++;
        }

        std::cout << "\nTerminating gracefully (Signal " << signal_handler.receivedSignal() << ")...\n";
        cap.release();
    } catch (const std::exception& ex) {
        std::cerr << "Fatal exception: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}