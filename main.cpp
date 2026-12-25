#include "HandTracker.hpp"
#include "Max7219.hpp"
#include "SignalHandler.hpp"
#include <sched.h>
#include <chrono>
#include <iostream>
#include <thread>

namespace {
// Reduced capture resolution lowers USB UVC bandwidth and YUYV-to-BGR CPU cost
// without degrading inference accuracy (models operate at 192x192 and 224x224)
constexpr int kCaptureWidth = 320;
constexpr int kCaptureHeight = 240;
} // namespace

/**
 * @brief Entry point for the Raspberry Pi hand-tracking and 7-segment SPI display pipeline.
 *
 * @par Architecture & Lifecycle Order:
 * 1. Constructs `SignalHandler` first so `SIGINT`/`SIGTERM` interception outlives all hardware handles.
 * 2. Initializes `HandTracker` (TFLite palm + landmark models, 2 threads) and `Max7219` (`/dev/spidev0.0`).
 * 3. Opens `/dev/video0` via V4L2 in `320x240` `YUYV` mode and loops until signal termination.
 * 4. Measures per-frame capture, processing, and overall latency, debounces display/console updates
 *    over `kDebounceFrames` consecutive frames, and exits cleanly via RAII teardown
 *    (`~VideoCapture`, `~Max7219`, `~SignalHandler`).
 *
 * @return `0` on graceful signal-driven termination, `1` if camera open fails or a fatal exception is thrown.
 *
 * @pre Working directory contains `"hand_detector.tflite"` and `"hand_landmarks_detector.tflite"`;
 *      `/dev/video0` and `/dev/spidev0.0` are accessible to the calling user.
 * @post All hardware devices are released and MAX7219 LEDs are blanked/shut down prior to process exit.
 */
int main() {
    try {
        // Install POSIX SIGINT/SIGTERM handlers first so destruction restores them last (LIFO RAII order)
        SignalHandler signal_handler;

        // Load TFLite models from CWD (thresholds: 0.65 palm detection, 0.50 landmark tracking, 2 CPU threads)
        HandTracker tracker("hand_detector.tflite", "hand_landmarks_detector.tflite", 0.65f, 0.50f, 2);
        // Open SPI display at 1 MHz and show '-' idle indicator before camera stream starts
        Max7219 display("/dev/spidev0.0", 1000000);
        display.showDash();

        // Open /dev/video0 explicitly through Linux V4L2 backend to ensure deterministic UVC negotiation
        cv::VideoCapture cap(0, cv::CAP_V4L2);
        cap.set(cv::CAP_PROP_FRAME_WIDTH, kCaptureWidth);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, kCaptureHeight);
        // Request uncompressed YUYV (4:2:2) to avoid MJPEG decoding overhead on embedded CPU
        cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('Y', 'U', 'Y', 'V'));

        if (!cap.isOpened()) {
            std::cerr << "CRITICAL ERROR: OpenCV cannot open /dev/video0\n";
            return 1;
        }

        std::cout << "Starting C++ camera detection (" << kCaptureWidth << "x" << kCaptureHeight
                  << ") + MAX7219 SPI display... (Press Ctrl+C to exit)\n";

        cv::Mat frame;
        HandResult result;
        int displayed_state = -2;   // State currently shown on the MAX7219 (-2 = uninitialized, -1 = dash, 0..5 = fingers)
        int candidate_state = -2;   // State measured in the current frame awaiting debounce confirmation
        int stable_frames = 0;      // Counter of consecutive frames with the same candidate_state
        constexpr int kDebounceFrames = 2; // Required consecutive identical frames before updating output

        while (signal_handler.shouldRun()) {
            // Use monotonic steady_clock so system wall-clock/NTP adjustments do not skew latency
            auto t0 = std::chrono::steady_clock::now();

            // Blocking V4L2 read returns false/empty either on camera error or EINTR from SignalHandler
            if (!cap.read(frame) || frame.empty()) {
                // Exit immediately without logging an error or sleeping if interrupted by SIGINT/SIGTERM
                if (!signal_handler.shouldRun()) {
                    break;
                }
                std::cerr << "ERROR: Empty frame received from camera! Retrying...\n";
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                continue;
            }
            auto t1 = std::chrono::steady_clock::now();

            // Run two-stage palm detection / ROI landmark tracking on the captured BGR frame
            bool detected = tracker.process(frame, result);
            // Map detection outcome to state: 0..5 raised fingers, or -1 when no hand is detected
            int current_state = detected ? result.raised_fingers : -1;

            // Compute capture, processing, and overall durations in ms plus instantaneous FPS (guard 0-div)
            auto t2 = std::chrono::steady_clock::now();
            double cap_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            double proc_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
            double latency_ms = std::chrono::duration<double, std::milli>(t2 - t0).count();
            double fps = (latency_ms > 0.0) ? (1000.0 / latency_ms) : 0.0;

            // Track consecutive frames with the same state to suppress transient flicker
            if (current_state == candidate_state) {
                stable_frames++;
            } else {
                candidate_state = current_state;
                stable_frames = 1;
            }

            // Commit console and MAX7219 updates only after the new state persists for kDebounceFrames frames
            if (stable_frames >= kDebounceFrames && candidate_state != displayed_state) {
                displayed_state = candidate_state;
                if (displayed_state >= 0) {
                    // Hand detected: log handedness, finger count, and latency breakdown, then show digit
                    std::cout << "Hand: " << result.hand_type
                              << " | Number of raised fingers: " << displayed_state
                              << " | OverAll: " << static_cast<int>(latency_ms) << " ms"
                              << " | Process: " << static_cast<int>(proc_ms) << " ms"
                              << " | Capture: " << static_cast<int>(cap_ms) << " ms"
                              << " (" << static_cast<int>(fps) << " FPS)\n";
                    display.showDigit(displayed_state);
                } else {
                    // No hand detected: log latency and show '-' on the 7-segment display
                    std::cout << "No hand detected"
                              << " | Latency: " << static_cast<int>(latency_ms) << " ms"
                              << " (" << static_cast<int>(fps) << " FPS)\n";
                    display.showDash();
                }
            }
        }

        std::cout << "\nTerminating gracefully (Signal " << signal_handler.receivedSignal() << ")...\n";
        // Release V4L2 device explicitly before display/signal RAII destructors run
        cap.release();
    } catch (const std::exception& ex) {
        std::cerr << "Fatal exception: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}