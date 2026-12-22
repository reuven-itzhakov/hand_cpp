#include "HandTracker.hpp"
#include "Max7219.hpp"
#include "SignalHandler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sched.h>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr int kCaptureWidth = 640;
constexpr int kCaptureHeight = 480;
constexpr int kDebounceFrames = 2;
constexpr size_t kReserveFrames = 20000;
constexpr size_t kWarmupFrames = 5;

struct FrameSample {
    size_t frame_idx = 0;
    double timestamp_ms = 0.0;
    double period_ms = 0.0;
    double cap_ms = 0.0;
    double proc_ms = 0.0;
    double cvt_ms = 0.0;
    double det_ms = 0.0;
    double det_infer_ms = 0.0;
    double lm_ms = 0.0;
    double lm_infer_ms = 0.0;
    double count_ms = 0.0;
    double spi_ms = 0.0;
    double latency_ms = 0.0;
    double jitter_ms = 0.0;
    double period_jitter_ms = 0.0;
    bool detected = false;
    int raw_fingers = -1;
    int displayed_state = -2;
    bool spi_updated = false;
    int det_calls = 0;
    int lm_calls = 0;
    bool tracking_fallback = false;
    float det_score = 0.0f;
    float lm_score = 0.0f;
};

inline double elapsedMs(std::chrono::steady_clock::time_point start,
                        std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void printUsage(const char* prog) {
    std::cout << "Usage: " << prog << " [options] [output.csv]\n"
              << "Options:\n"
              << "  --video <path>   Run benchmark on a pre-recorded video file\n"
              << "  --out <path>     Output CSV path (default: latency_jitter_log.csv)\n"
              << "  --resize         Resize video frames to " << kCaptureWidth << "x" << kCaptureHeight << "\n"
              << "  --no-spi         Skip opening /dev/spidev0.0\n"
              << "  -h, --help       Show this help message\n";
}

void writeCsv(const std::string& path, const std::vector<FrameSample>& samples) {
    std::ofstream file(path);
    if (!file.is_open()) {
        std::cerr << "ERROR: Could not open CSV output file: " << path << "\n";
        return;
    }

    file << "frame_idx,timestamp_ms,period_ms,cap_ms,proc_ms,cvt_ms,det_ms,det_infer_ms,"
            "lm_ms,lm_infer_ms,count_ms,spi_ms,latency_ms,jitter_ms,period_jitter_ms,"
            "detected,raw_fingers,displayed_state,spi_updated,det_calls,lm_calls,"
            "tracking_fallback,det_score,lm_score\n";

    file << std::fixed << std::setprecision(3);
    for (const auto& s : samples) {
        file << s.frame_idx << ','
             << s.timestamp_ms << ','
             << s.period_ms << ','
             << s.cap_ms << ','
             << s.proc_ms << ','
             << s.cvt_ms << ','
             << s.det_ms << ','
             << s.det_infer_ms << ','
             << s.lm_ms << ','
             << s.lm_infer_ms << ','
             << s.count_ms << ','
             << s.spi_ms << ','
             << s.latency_ms << ','
             << s.jitter_ms << ','
             << s.period_jitter_ms << ','
             << (s.detected ? 1 : 0) << ','
             << s.raw_fingers << ','
             << s.displayed_state << ','
             << (s.spi_updated ? 1 : 0) << ','
             << s.det_calls << ','
             << s.lm_calls << ','
             << (s.tracking_fallback ? 1 : 0) << ','
             << s.det_score << ','
             << s.lm_score << '\n';
    }
    std::cout << "Saved " << samples.size() << " frame records to " << path << "\n";
}

void printMetricStats(const std::string& label, std::vector<double> vals) {
    if (vals.empty()) {
        std::cout << "  " << label << ": (no samples)\n";
        return;
    }

    double sum = 0.0;
    for (double v : vals) {
        sum += v;
    }
    double mean = sum / static_cast<double>(vals.size());

    double sq_sum = 0.0;
    for (double v : vals) {
        double d = v - mean;
        sq_sum += d * d;
    }
    double stddev = std::sqrt(sq_sum / static_cast<double>(vals.size()));

    std::sort(vals.begin(), vals.end());
    auto pct = [&](double p) -> double {
        double idx = (p / 100.0) * static_cast<double>(vals.size() - 1);
        size_t lo = static_cast<size_t>(std::floor(idx));
        size_t hi = static_cast<size_t>(std::ceil(idx));
        double frac = idx - static_cast<double>(lo);
        return vals[lo] * (1.0 - frac) + vals[hi] * frac;
    };

    std::cout << std::fixed << std::setprecision(3)
              << "  " << label << " (n=" << vals.size() << "): "
              << "mean=" << mean << " ms, std=" << stddev
              << ", min=" << vals.front()
              << ", p50=" << pct(50.0)
              << ", p95=" << pct(95.0)
              << ", p99=" << pct(99.0)
              << ", max=" << vals.back() << " ms\n";
}

void printSummary(const std::vector<FrameSample>& samples, bool video_mode) {
    if (samples.empty()) {
        std::cout << "No frames captured.\n";
        return;
    }

    size_t start_idx = (samples.size() > kWarmupFrames) ? kWarmupFrames : 0;
    std::vector<double> all_lat, all_cap, all_proc, all_period, all_jit, all_pjit;
    std::vector<double> track_lat, track_jit, det_lat;

    for (size_t i = start_idx; i < samples.size(); ++i) {
        const auto& s = samples[i];
        all_lat.push_back(s.latency_ms);
        all_cap.push_back(s.cap_ms);
        all_proc.push_back(s.proc_ms);
        if (s.period_ms > 0.0) {
            all_period.push_back(s.period_ms);
        }
        if (s.frame_idx > 0) {
            all_jit.push_back(s.jitter_ms);
        }
        if (s.frame_idx > 1) {
            all_pjit.push_back(s.period_jitter_ms);
        }
        if (s.det_calls == 0 && s.lm_calls == 1) {
            track_lat.push_back(s.latency_ms);
            if (s.frame_idx > 0) {
                track_jit.push_back(s.jitter_ms);
            }
        } else if (s.det_calls > 0) {
            det_lat.push_back(s.latency_ms);
        }
    }

    std::cout << "\n=== Latency & Jitter Summary (source: "
              << (video_mode ? "video" : "camera")
              << ", warmup skipped: " << start_idx << " frames) ===\n";
    printMetricStats("All End-to-End Latency", all_lat);
    printMetricStats(video_mode ? "All Decode (Video)" : "All Capture (V4L2)", all_cap);
    printMetricStats("All Process (TFLite+CV)", all_proc);
    printMetricStats("All Loop Period", all_period);
    printMetricStats("All Latency Jitter |dL|", all_jit);
    printMetricStats("All Period Jitter |dT|", all_pjit);
    printMetricStats("Tracking-Only Latency", track_lat);
    printMetricStats("Tracking-Only Jitter", track_jit);
    printMetricStats("Detection/Fallback Lat", det_lat);

    if (!all_period.empty()) {
        double mean_period = 0.0;
        for (double p : all_period) {
            mean_period += p;
        }
        mean_period /= static_cast<double>(all_period.size());
        if (mean_period > 0.0) {
            std::cout << std::fixed << std::setprecision(2)
                      << "  Effective Avg FPS (from period): " << (1000.0 / mean_period) << " FPS\n";
        }
    }
}
} // namespace

int main(int argc, char* argv[]) {
    std::string video_path;
    std::string csv_path = "latency_jitter_log.csv";
    bool use_spi = true;
    bool resize_to_capture = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--video") {
            if (i + 1 >= argc) {
                std::cerr << "ERROR: --video requires a file path\n";
                printUsage(argv[0]);
                return 1;
            }
            video_path = argv[++i];
        } else if (arg == "--out") {
            if (i + 1 >= argc) {
                std::cerr << "ERROR: --out requires a CSV file path\n";
                printUsage(argv[0]);
                return 1;
            }
            csv_path = argv[++i];
        } else if (arg == "--no-spi") {
            use_spi = false;
        } else if (arg == "--resize") {
            resize_to_capture = true;
        } else if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } else if (!arg.empty() && arg[0] != '-') {
            csv_path = arg;
        } else {
            std::cerr << "ERROR: Unknown argument: " << arg << "\n";
            printUsage(argv[0]);
            return 1;
        }
    }

    const bool video_mode = !video_path.empty();

    try {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(3, &cpuset);
        if (sched_setaffinity(0, sizeof(cpu_set_t), &cpuset) != 0) {
            std::cerr << "Warning: Failed to set CPU affinity\n";
        }

        SignalHandler signal_handler;

        // Note: num_threads=1 (pinned to CPU 3)
        HandTracker tracker("hand_detector.tflite", "hand_landmarks_detector.tflite", 0.65f, 0.50f, 1);

        std::unique_ptr<Max7219> display;
        if (use_spi) {
            display.reset(new Max7219("/dev/spidev0.0", 1000000));
            display->showDash();
        }

        cv::VideoCapture cap;
        if (video_mode) {
            cap.open(video_path);
            if (!cap.isOpened()) {
                std::cerr << "CRITICAL ERROR: OpenCV cannot open video file: " << video_path << "\n";
                return 1;
            }
        } else {
            cap.open(0, cv::CAP_V4L2);
            cap.set(cv::CAP_PROP_FRAME_WIDTH, kCaptureWidth);
            cap.set(cv::CAP_PROP_FRAME_HEIGHT, kCaptureHeight);
            cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('Y', 'U', 'Y', 'V'));
            if (!cap.isOpened()) {
                std::cerr << "CRITICAL ERROR: OpenCV cannot open /dev/video0\n";
                return 1;
            }
        }

        std::vector<FrameSample> samples;
        if (video_mode) {
            int vw = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
            int vh = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
            double vfps = cap.get(cv::CAP_PROP_FPS);
            double vframes = cap.get(cv::CAP_PROP_FRAME_COUNT);

            std::cout << "Video benchmark started: " << video_path
                      << " (" << vw << "x" << vh << ", " << vfps << " FPS";
            if (vframes > 0.0) {
                std::cout << ", " << static_cast<size_t>(vframes) << " frames";
            }
            std::cout << ", output: " << csv_path << ").\n";

            if ((vw != kCaptureWidth || vh != kCaptureHeight) && !resize_to_capture) {
                std::cout << "Note: Video resolution differs from camera ("
                          << kCaptureWidth << "x" << kCaptureHeight
                          << "). Pass --resize to match camera dimensions.\n";
            }

            if (vframes > 0.0 && vframes < 500000.0) {
                samples.reserve(std::max(kReserveFrames, static_cast<size_t>(vframes)));
            } else {
                samples.reserve(kReserveFrames);
            }
        } else {
            samples.reserve(kReserveFrames);
            std::cout << "Camera benchmark started (" << kCaptureWidth << "x" << kCaptureHeight
                      << ", output: " << csv_path << "). Logging in RAM until Ctrl+C...\n";
        }

        cv::Mat raw_frame;
        cv::Mat frame;
        HandResult result;
        int displayed_state = -2;
        int candidate_state = -2;
        int stable_frames = 0;

        const auto run_start = std::chrono::steady_clock::now();
        bool has_prev_frame = false;
        bool has_prev_period = false;
        bool video_ended = false;
        auto prev_t0 = run_start;
        double prev_latency_ms = 0.0;
        double prev_period_ms = 0.0;
        size_t frame_idx = 0;

        while (signal_handler.shouldRun()) {
            auto t0 = std::chrono::steady_clock::now();

            if (!cap.read(raw_frame) || raw_frame.empty()) {
                if (!signal_handler.shouldRun()) {
                    break;
                }
                if (video_mode) {
                    video_ended = true;
                    break;
                }
                std::cerr << "ERROR: Empty frame received from camera! Retrying...\n";
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                continue;
            }

            if (video_mode && resize_to_capture &&
                (raw_frame.cols != kCaptureWidth || raw_frame.rows != kCaptureHeight)) {
                cv::resize(raw_frame, frame, cv::Size(kCaptureWidth, kCaptureHeight),
                           0, 0, cv::INTER_AREA);
            } else {
                frame = raw_frame;
            }
            auto t1 = std::chrono::steady_clock::now();

            bool detected = tracker.process(frame, result);
            int current_state = detected ? result.raised_fingers : -1;
            auto t2 = std::chrono::steady_clock::now();

            if (current_state == candidate_state) {
                stable_frames++;
            } else {
                candidate_state = current_state;
                stable_frames = 1;
            }

            bool spi_updated = false;
            double spi_ms = 0.0;
            if (stable_frames >= kDebounceFrames && candidate_state != displayed_state) {
                displayed_state = candidate_state;
                if (display) {
                    auto t_spi0 = std::chrono::steady_clock::now();
                    if (displayed_state >= 0) {
                        display->showDigit(displayed_state);
                    } else {
                        display->showDash();
                    }
                    spi_ms = elapsedMs(t_spi0, std::chrono::steady_clock::now());
                    spi_updated = true;
                }
            }

            auto t3 = std::chrono::steady_clock::now();
            double cap_ms = elapsedMs(t0, t1);
            double proc_ms = elapsedMs(t1, t2);
            double latency_ms = elapsedMs(t0, t3);

            double period_ms = 0.0;
            double period_jitter_ms = 0.0;
            if (has_prev_frame) {
                period_ms = elapsedMs(prev_t0, t0);
                if (has_prev_period) {
                    period_jitter_ms = std::abs(period_ms - prev_period_ms);
                }
                prev_period_ms = period_ms;
                has_prev_period = true;
            }
            double jitter_ms = has_prev_frame ? std::abs(latency_ms - prev_latency_ms) : 0.0;

            prev_t0 = t0;
            prev_latency_ms = latency_ms;
            has_prev_frame = true;

            const FrameMetrics& m = tracker.getLastMetrics();
            FrameSample s;
            s.frame_idx = frame_idx++;
            s.timestamp_ms = elapsedMs(run_start, t0);
            s.period_ms = period_ms;
            s.cap_ms = cap_ms;
            s.proc_ms = proc_ms;
            s.cvt_ms = m.cvt_ms;
            s.det_ms = m.det_ms;
            s.det_infer_ms = m.det_infer_ms;
            s.lm_ms = m.lm_ms;
            s.lm_infer_ms = m.lm_infer_ms;
            s.count_ms = m.count_ms;
            s.spi_ms = spi_ms;
            s.latency_ms = latency_ms;
            s.jitter_ms = jitter_ms;
            s.period_jitter_ms = period_jitter_ms;
            s.detected = detected;
            s.raw_fingers = current_state;
            s.displayed_state = displayed_state;
            s.spi_updated = spi_updated;
            s.det_calls = m.det_calls;
            s.lm_calls = m.lm_calls;
            s.tracking_fallback = m.tracking_fallback;
            s.det_score = m.det_score;
            s.lm_score = m.lm_score;
            samples.push_back(s);
        }

        if (video_ended) {
            std::cout << "\nFinished processing video (" << frame_idx << " frames).\n";
        } else {
            std::cout << "\nTerminating gracefully (Signal " << signal_handler.receivedSignal() << ")...\n";
        }
        cap.release();

        writeCsv(csv_path, samples);
        printSummary(samples, video_mode);
    } catch (const std::exception& ex) {
        std::cerr << "Fatal exception: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}