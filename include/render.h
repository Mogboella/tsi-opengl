#pragma once

#include <cstdint>

struct RenderStats {
  float frameMs = 0.0f;
  float updateMs = 0.0f;
  float renderMs = 0.0f;
  uint32_t activeVoxels = 0;
  uint32_t refineOverEpsilon = 0;
  uint32_t queueOutput = 0;
  uint32_t voxelSlots = 0;
  uint32_t splits = 0;
  uint32_t queueSize = 0;
};
