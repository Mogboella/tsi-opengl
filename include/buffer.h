#pragma once

#include <cstddef>
#include <cstdint>

// Host-side mirrors for GPU SSBO layouts used by TSI compute passes.

struct alignas(8) Interval {
  float lo;
  float hi;
};

struct alignas(16) GpuInstruction {
  uint32_t opcode_uses = 0;
  uint32_t larg_rarg = 0;
  uint32_t index_ = 0;
  float literal = 0.0f;
  Interval val{};
  Interval sens{};
};

struct alignas(16) TapeRegion {
  uint32_t instruction_count = 0;
  uint32_t _pad0[3] = {0, 0, 0};
  GpuInstruction instructions[4096]{}; // TONOTE: check shader max as well
};

struct alignas(16) Voxel {
  Interval x{};
  Interval y{};
  Interval z{};
  float t = 0.0f;
  uint32_t child_count = 0;
  uint32_t children[8]{};
  float f = 0.0f;
  float dx = 0.0f;
  float dy = 0.0f;
  float dz = 0.0f;
  float time_err = 0.0f;
  float fast = 0.0f;
  float debug = 0.0f;
  float _pad1 = 0.0f;
};

struct alignas(16) TsiMemory {
  uint32_t input_queue_count = 0;
  uint32_t start_of_empty_tape = 0;
  uint32_t next_voxel_slot = 1;
  uint32_t tape_capacity = 0;
  uint32_t voxel_capacity = 0;
  uint32_t _pad0[3] = {0, 0, 0};
};

struct alignas(16) TsiUniforms {
  float time = 0.0f;
  float dt = 0.0f;
  float delta = 0.01f;
  float epsilon = 0.0f;
  uint32_t resolution_x = 1280;
  uint32_t resolution_y = 720;
  uint32_t localsubdiv = 8;
  uint32_t flags = 0;
  uint32_t input_queue_count = 0;
  uint32_t queue_cap = 0;
  uint32_t ubo_pad[2] = {0, 0};
  float view[16]{};  
};

static_assert(sizeof(TsiUniforms) == 112);
static_assert(offsetof(TsiUniforms, input_queue_count) == 32);
static_assert(offsetof(TsiUniforms, view) == 48);
