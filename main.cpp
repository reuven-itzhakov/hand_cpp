#include "HandTracker.hpp"
#include <dirent.h>
#include <sched.h>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cmath>
#include <sys/stat.h>

namespace {

bool isSupportedImage(const std::string& filename) {
    size_t dot = filename.find_last_of('.');
    if (dot == std::string::npos) return false;
    std::string ext = filename.substr(dot);
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return (ext == ".jpg" || ext == ".jpeg" || ext == ".png");
}

// מחלץ מסכה של 5 סיביות מתחילת שם הקובץ (למשל "10011 (1).jpg" -> "10011")
bool extractExpectedMask(const std::string& filename, std::string& out_mask) {
    size_t dot = filename.find_last_of('.');
    std::string stem = (dot == std::string::npos) ? filename : filename.substr(0, dot);

    if (stem.size() < 5) return false;
    for (int i = 0; i < 5; ++i) {
        if (stem[i] != '0' && stem[i] != '1') return false;
    }
    // מונע התאמה שגויה לרצף של יותר מ-5 ספרות (למשל "100110.jpg")
    if (stem.size() > 5 && std::isdigit(static_cast<unsigned char>(stem[5]))) {
        return false;
    }

    out_mask = stem.substr(0, 5);
    return true;
}

std::vector<std::string> listFiles(const std::string& dir_path) {
    DIR* dir = opendir(dir_path.c_str());
    if (!dir) {
        throw std::runtime_error("Cannot open directory: " + dir_path);
    }

    std::vector<std::string> files;
    while (struct dirent* entry = readdir(dir)) {
        std::string name(entry->d_name);
        if (name == "." || name == "..") continue;
        files.push_back(name);
    }
    closedir(dir);

    std::sort(files.begin(), files.end());
    return files;
}

void saveFailDebug(const cv::Mat& img, const std::string& filename,
                   const HandResult& res) {
    cv::Mat dbg = img.clone();
    const auto& lms = res.landmarks;

    const int edges[][2] = {
        {0,1},{1,2},{2,3},{3,4},
        {0,5},{5,6},{6,7},{7,8},
        {0,9},{9,10},{10,11},{11,12},
        {0,13},{13,14},{14,15},{15,16},
        {0,17},{17,18},{18,19},{19,20},
        {5,9},{9,13},{13,17}
    };
    for (const auto& e : edges) {
        cv::line(dbg, lms[e[0]], lms[e[1]], cv::Scalar(0, 255, 0), 1);
    }
    for (size_t i = 0; i < lms.size(); ++i) {
        cv::Scalar color = (i == 3 || i == 4) ? cv::Scalar(0, 0, 255) : cv::Scalar(255, 0, 0);
        cv::circle(dbg, lms[i], 2, color, -1);
    }
    cv::imwrite("debug_fails/" + filename, dbg);

    int palm_w = std::abs(lms[5].x - lms[17].x);
    int thumb_margin = std::max(4, static_cast<int>(palm_w * 0.18f));
    int thumb_dx = (res.hand_type == "Right")
        ? (lms[4].x - lms[3].x)
        : (lms[3].x - lms[4].x);

    auto dist = [&](int a, int b) {
        return std::hypot(static_cast<double>(lms[a].x - lms[b].x),
                          static_cast<double>(lms[a].y - lms[b].y));
    };
    double d4_17 = dist(4, 17);
    double d3_17 = dist(3, 17);
    double ratio = (d3_17 > 0.0) ? (d4_17 / d3_17) : 0.0;

    std::cout << "    -> palm_w=" << palm_w
              << " thumb_dx=" << thumb_dx << " (need>" << thumb_margin << ")"
              << " | d(4,17)/d(3,17)=" << ratio
              << " | dy(pip-tip): I=" << (lms[6].y - lms[8].y)
              << " M=" << (lms[10].y - lms[12].y)
              << " R=" << (lms[14].y - lms[16].y)
              << " P=" << (lms[18].y - lms[20].y) << "\n";
}
} // namespace

int main() {
    try {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(3, &cpuset);
        if (sched_setaffinity(0, sizeof(cpu_set_t), &cpuset) != 0) {
            std::cerr << "Warning: Failed to set CPU affinity\n";
        }

        HandTracker tracker("hand_detector.tflite", "hand_landmarks_detector.tflite", 0.65f, 0.50f, 1);

        const std::string test_dir = "test_data";
        std::vector<std::string> files = listFiles(test_dir);

        int total_tested = 0;
        int exact_passed = 0;
        int count_passed = 0;
        int no_hand = 0;
        int skipped = 0;
        int read_errors = 0;
        double total_ms = 0.0;

        mkdir("debug_fails", 0755);

        for (const std::string& filename : files) {
            std::string expected_mask;
            if (!isSupportedImage(filename) || !extractExpectedMask(filename, expected_mask)) {
                skipped++;
                std::cout << "[SKIP] " << filename << "\n";
                continue;
            }

            int expected_count = static_cast<int>(
                std::count(expected_mask.begin(), expected_mask.end(), '1'));
            std::string path = test_dir + "/" + filename;

            cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
            if (img.empty()) {
                read_errors++;
                std::cerr << "[ERROR] Cannot read: " << path << "\n";
                continue;
            }

            tracker.resetTracking();
            HandResult result;

            auto t0 = std::chrono::steady_clock::now();
            bool detected = tracker.process(img, result);
            auto t1 = std::chrono::steady_clock::now();
            double latency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            total_tested++;
            total_ms += latency_ms;

            if (!detected) {
                no_hand++;
                std::cout << "[FAIL] " << filename
                          << " | Expected: " << expected_mask << " (" << expected_count << ")"
                          << " | Got: NO HAND"
                          << " | Latency: " << static_cast<int>(latency_ms) << " ms\n";
                continue;
            }

            bool mask_ok = (result.finger_mask == expected_mask);
            bool count_ok = (result.raised_fingers == expected_count);
            if (mask_ok) exact_passed++;
            if (count_ok) count_passed++;

            std::cout << (mask_ok ? "[PASS] " : "[FAIL] ") << filename
                      << " | Expected: " << expected_mask << " (" << expected_count << ")"
                      << " | Got: " << result.finger_mask << " (" << result.raised_fingers << ")"
                      << " | Hand: " << result.hand_type
                      << " | Latency: " << static_cast<int>(latency_ms) << " ms\n";

            if (!mask_ok) {
                saveFailDebug(img, filename, result);
            }
        }

        double avg_ms = (total_tested > 0) ? (total_ms / total_tested) : 0.0;
        std::cout << "\n--- Results ---\n"
                  << "Tested: " << total_tested
                  << " (Skipped: " << skipped << ", Read errors: " << read_errors << ")\n"
                  << "Exact mask match: " << exact_passed << "/" << total_tested << "\n"
                  << "Count-only match: " << count_passed << "/" << total_tested << "\n"
                  << "No hand detected: " << no_hand << "\n"
                  << "Avg inference latency (with palm detect): " << static_cast<int>(avg_ms) << " ms\n";
    } catch (const std::exception& ex) {
        std::cerr << "Fatal exception: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}