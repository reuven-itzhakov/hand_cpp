#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>
#include <tensorflow/lite/interpreter.h>
#include <tensorflow/lite/kernels/register.h>
#include <tensorflow/lite/model.h>

void print_tensor_details(const char* label, const TfLiteTensor* tensor) {
    std::cout << "  " << label << " (" << (tensor->name ? tensor->name : "unnamed") << "): "
              << "type=" << TfLiteTypeGetName(tensor->type) << ", dims=[";
    for (int i = 0; i < tensor->dims->size; ++i) {
        std::cout << tensor->dims->data[i] << (i + 1 < tensor->dims->size ? ", " : "");
    }
    std::cout << "]\n";
}

bool inspect_model(const std::string& model_path) {
    std::cout << "\n--- Loading model: " << model_path << " ---\n";
    auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
    if (!model) {
        std::cerr << "[ERROR] Failed to load model file: " << model_path << "\n";
        return false;
    }

    tflite::ops::builtin::BuiltinOpResolver resolver;
    std::unique_ptr<tflite::Interpreter> interpreter;
    tflite::InterpreterBuilder(*model, resolver)(&interpreter);
    if (!interpreter) {
        std::cerr << "[ERROR] Failed to construct interpreter.\n";
        return false;
    }

    interpreter->SetNumThreads(4); // ניצול 4 הליבות של ה-Raspberry Pi 5
    if (interpreter->AllocateTensors() != kTfLiteOk) {
        std::cerr << "[ERROR] AllocateTensors() failed.\n";
        return false;
    }

    std::cout << "[OK] Tensors allocated successfully.\n";
    for (int idx : interpreter->inputs()) {
        print_tensor_details("Input ", interpreter->tensor(idx));
    }
    for (int idx : interpreter->outputs()) {
        print_tensor_details("Output", interpreter->tensor(idx));
    }
    return true;
}

int main() {
    // 1. בדיקת טעינת המודלים של MediaPipe
    bool m1 = inspect_model("hand_detector.tflite");
    bool m2 = inspect_model("hand_landmarks_detector.tflite");
    if (!m1 || !m2) {
        return 1;
    }

    // 2. בדיקת לכידת פריים ממצלמת LifeCam HD-3000 דרך V4L2
    std::cout << "\n--- Testing Camera (/dev/video0) ---\n";
    cv::VideoCapture cap(0, cv::CAP_V4L2);
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
    cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('Y', 'U', 'Y', 'V'));

    if (!cap.isOpened()) {
        std::cerr << "[ERROR] OpenCV failed to open /dev/video0.\n";
        return 1;
    }

    cv::Mat frame;
    cap >> frame;
    if (frame.empty()) {
        std::cerr << "[ERROR] Captured empty frame.\n";
        return 1;
    }

    std::cout << "[OK] Frame captured: " << frame.cols << "x" << frame.rows
              << ", channels=" << frame.channels() << "\n";

    cap.release();
    return 0;
}