#pragma once

#include "HandTracker.hpp"
#include <cstddef>
#include <string>

/**
 * @brief Saves all pipeline input/output images, affine transform overlays,
 *        a combined 8-panel flow board, and a transform_info.txt report.
 *
 * @return Full path to the created snapshot directory, or empty string on failure.
 */
std::string savePipelineSnapshot(const std::string& base_dir,
                                 const std::string& tag,
                                 size_t frame_idx,
                                 const PipelineDebug& dbg);