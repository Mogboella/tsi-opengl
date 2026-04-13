#pragma once

#include <cstdint>
#include <string>

namespace compute_paths {
inline const std::string kLegacyCore = "assets/shaders/compute/core.comp";
inline const std::string kTsiUpdate = "assets/shaders/compute/tsi_update.comp";
inline const std::string kTsiRender = "assets/shaders/compute/tsi_render.comp";
} // namespace compute_paths

enum class RenderMode {
  LegacySphereTrace = 0,
  TsiTwoPass = 1,
};

// Lower bits of `TsiUniforms::flags` (GPU `uFlags`).
namespace tsi_flags {
inline constexpr uint32_t kFullStructureUpdate = 1u << 0;
inline constexpr uint32_t kHighlightUpdatedVoxels = 1u << 1;
} // namespace tsi_flags

struct TsiParams {
  int localSubdiv = 8;
  float epsilon = 0.05f;
  float delta = 0.01f;
  bool sweptVolume = false;
  bool pointSample = true;
  bool fastEnabled = true;
  bool lipschitzCorrected = false;
  bool normalViz = false;
};
