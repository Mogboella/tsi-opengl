#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include "buffer.h"
#include "compute.h"
#include "render.h"

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#ifndef GL_COMPUTE_SHADER
#define GL_COMPUTE_SHADER 0x91B9
#endif
#ifndef GL_SHADER_IMAGE_ACCESS_BARRIER_BIT
#define GL_SHADER_IMAGE_ACCESS_BARRIER_BIT 0x00000020
#endif
#ifndef GL_WRITE_ONLY
#define GL_WRITE_ONLY 0x88B9
#endif
#ifndef GL_SHADER_STORAGE_BUFFER
#define GL_SHADER_STORAGE_BUFFER 0x90D2
#endif
#ifndef GL_SHADER_STORAGE_BARRIER_BIT
#define GL_SHADER_STORAGE_BARRIER_BIT 0x00002000
#endif

namespace
{
  using DispatchComputeFn = void (*)(GLuint, GLuint, GLuint);
  using BindImageTextureFn =
      void (*)(GLuint, GLuint, GLint, GLboolean, GLint, GLenum, GLenum);
  using MemoryBarrierFn = void (*)(GLbitfield);

  struct Camera
  {
    glm::vec3 position{0.0f, 0.0f, -3.0f};
    float yaw = 90.0f;
    float pitch = 0.0f;
    float fov = 70.0f;
    float moveSpeed = 2.5f;
    float mouseSensitivity = 0.08f;
  };

  struct RuntimeState
  {
    int width = 1280;
    int height = 720;
    bool firstMouse = true;
    bool captureMouse = true;
    bool requestReload = false;
    bool paused = false;
    bool vsync = true;
    bool useFullscreen = false;
    float fixedDelta = 1.0f / 60.0f;
    float deltaTime = 0.0f;
    float time = 0.0f;
    double lastMouseX = 0.0;
    double lastMouseY = 0.0;
  };

  struct GLObjects
  {
    GLuint computeProgram = 0;
    GLuint graphicsProgram = 0;
    GLuint outputTexture = 0;
    GLuint quadVAO = 0;
    GLuint quadVBO = 0;
  };

  static RuntimeState g_runtime;
  static Camera g_camera;
  static GLFWwindow *g_window = nullptr;
  static GLObjects g_gl;
  static DispatchComputeFn g_glDispatchCompute = nullptr;
  static BindImageTextureFn g_glBindImageTexture = nullptr;
  static MemoryBarrierFn g_glMemoryBarrier = nullptr;
  static std::string g_imguiGlslVersion = "#version 460";

  constexpr size_t kMaxVoxels = 262144;
  constexpr size_t kQueueUints = 262144;
  constexpr size_t kProcessedListVids = 4096;

  struct TsiGpu
  {
    GLuint voxelSSBO = 0;
    GLuint queueBuffers[2]{0, 0};
    GLuint queueAtomicSSBO = 0;
    GLuint processedSSBO = 0;
    GLuint memSSBO = 0;
    GLuint tapeSSBO = 0;
    GLuint statsSSBO = 0;
    GLuint uboTsi = 0;
    GLuint updateProgram = 0;
    GLuint renderProgram = 0;
    GLuint timerUpdate[2]{0, 0};
    GLuint timerRender[2]{0, 0};
    GLuint legacyTimer[2]{0, 0};
    int timerFrame = 0;
    int legacyTimerFrame = 0;
  };

  static TsiGpu g_tsi;
  static RenderMode g_renderMode = RenderMode::LegacySphereTrace;
  static RenderStats g_tsiPerf{};
  static TsiParams g_tsiParams{};
  static bool g_fullRecompute = false;
  static bool g_tsiQueueInputIsA = true;
  static uint32_t g_tsiLastOutQueueCount = 1;
  static bool g_highlightUpdates = false;
  static bool g_showAdvancedHud = false;
  static float g_cachedLegacyComputeMs = 0.0f;

  struct HudSmoothStats
  {
    bool initialized = false;
    float legacyComputeMs = 0.0f;
    float tsiUpdateMs = 0.0f;
    float tsiRenderMs = 0.0f;
    float activeVoxels = 0.0f;
    float overEpsilon = 0.0f;
    float queueOutput = 0.0f;
    float voxelSlots = 0.0f;
    float splits = 0.0f;
  };

  static HudSmoothStats g_hudSmooth{};

  struct BenchmarkConfig
  {
    bool enabled = false;
    uint32_t frames = 300;
    uint32_t warmup = 30;
    float dt = 1.0f / 60.0f;
    float delta = 0.01f;
    float epsilon = 0.05f;
    int localSubdiv = 8;
    std::string outputPath = "benchmark.csv";
  };

  enum class BenchmarkPass
  {
    FullVisit,
    Incremental,
  };

  struct BenchmarkRow
  {
    BenchmarkPass pass = BenchmarkPass::FullVisit;
    uint32_t frame = 0;
    float updateMs = 0.0f;
    float renderMs = 0.0f;
    float totalMs = 0.0f;
  };

  struct BenchmarkSummary
  {
    std::vector<BenchmarkRow> rows;
    float fullVisitTotalMs = 0.0f;
    float incrementalTotalMs = 0.0f;
    float totalSpeedup = 0.0f;
    float avgPerFrameSpeedup = 0.0f;
  };
} // namespace

static glm::vec3 CameraFront();
static bool ParseBenchmarkArgs(int argc, char **argv, BenchmarkConfig &cfg);
static void ResetTsiState();
static bool WriteBenchmarkCsv(const BenchmarkConfig &cfg,
                              const BenchmarkSummary &summary);
static bool RunBenchmark(const BenchmarkConfig &cfg);

static float SmoothTowards(float current, float target, float frameDt)
{
  const float clampedDt = std::max(frameDt, 0.0f);
  const float halfLife = 0.35f;
  const float blend = 1.0f - std::exp(-0.69314718f * clampedDt / halfLife);
  return current + (target - current) * blend;
}

static void UpdateHudSmoothing(float frameDt)
{
  if (!g_hudSmooth.initialized)
  {
    g_hudSmooth.initialized = true;
    g_hudSmooth.legacyComputeMs = g_cachedLegacyComputeMs;
    g_hudSmooth.tsiUpdateMs = g_tsiPerf.updateMs;
    g_hudSmooth.tsiRenderMs = g_tsiPerf.renderMs;
    g_hudSmooth.activeVoxels = static_cast<float>(g_tsiPerf.activeVoxels);
    g_hudSmooth.overEpsilon = static_cast<float>(g_tsiPerf.refineOverEpsilon);
    g_hudSmooth.queueOutput = static_cast<float>(g_tsiPerf.queueOutput);
    g_hudSmooth.voxelSlots = static_cast<float>(g_tsiPerf.voxelSlots);
    g_hudSmooth.splits = static_cast<float>(g_tsiPerf.splits);
    return;
  }

  g_hudSmooth.legacyComputeMs =
      SmoothTowards(g_hudSmooth.legacyComputeMs, g_cachedLegacyComputeMs, frameDt);
  g_hudSmooth.tsiUpdateMs =
      SmoothTowards(g_hudSmooth.tsiUpdateMs, g_tsiPerf.updateMs, frameDt);
  g_hudSmooth.tsiRenderMs =
      SmoothTowards(g_hudSmooth.tsiRenderMs, g_tsiPerf.renderMs, frameDt);
  g_hudSmooth.activeVoxels = SmoothTowards(
      g_hudSmooth.activeVoxels, static_cast<float>(g_tsiPerf.activeVoxels), frameDt);
  g_hudSmooth.overEpsilon = SmoothTowards(
      g_hudSmooth.overEpsilon, static_cast<float>(g_tsiPerf.refineOverEpsilon), frameDt);
  g_hudSmooth.queueOutput = SmoothTowards(
      g_hudSmooth.queueOutput, static_cast<float>(g_tsiPerf.queueOutput), frameDt);
  g_hudSmooth.voxelSlots = SmoothTowards(
      g_hudSmooth.voxelSlots, static_cast<float>(g_tsiPerf.voxelSlots), frameDt);
  g_hudSmooth.splits = SmoothTowards(
      g_hudSmooth.splits, static_cast<float>(g_tsiPerf.splits), frameDt);
}

static float CurrentTsiAvgMs()
{
  return g_hudSmooth.tsiUpdateMs + g_hudSmooth.tsiRenderMs;
}

static float CurrentSpeedup()
{
  const float tsiMs = CurrentTsiAvgMs();
  if (tsiMs <= 1e-5f)
  {
    return 0.0f;
  }
  return g_hudSmooth.legacyComputeMs / tsiMs;
}

static const char *BenchmarkPassName(BenchmarkPass pass)
{
  switch (pass)
  {
  case BenchmarkPass::FullVisit:
    return "full_visit";
  case BenchmarkPass::Incremental:
    return "incremental";
  }
  return "unknown";
}

static bool ParseUnsignedArg(const char *value, uint32_t &out)
{
  if (!value)
  {
    return false;
  }
  try
  {
    out = static_cast<uint32_t>(std::stoul(value));
    return true;
  }
  catch (const std::exception &)
  {
    return false;
  }
}

static bool ParseIntArg(const char *value, int &out)
{
  if (!value)
  {
    return false;
  }
  try
  {
    out = std::stoi(value);
    return true;
  }
  catch (const std::exception &)
  {
    return false;
  }
}

static bool ParseFloatArg(const char *value, float &out)
{
  if (!value)
  {
    return false;
  }
  try
  {
    out = std::stof(value);
    return true;
  }
  catch (const std::exception &)
  {
    return false;
  }
}

static bool ParseBenchmarkArgs(int argc, char **argv, BenchmarkConfig &cfg)
{
  for (int i = 1; i < argc; ++i)
  {
    const std::string arg = argv[i];
    if (arg == "--benchmark")
    {
      cfg.enabled = true;
    }
    else if (arg == "--frames")
    {
      if (i + 1 >= argc || !ParseUnsignedArg(argv[++i], cfg.frames))
      {
        std::cerr << "Invalid value for --frames\n";
        return false;
      }
    }
    else if (arg == "--dt")
    {
      if (i + 1 >= argc || !ParseFloatArg(argv[++i], cfg.dt))
      {
        std::cerr << "Invalid value for --dt\n";
        return false;
      }
    }
    else if (arg == "--delta")
    {
      if (i + 1 >= argc || !ParseFloatArg(argv[++i], cfg.delta))
      {
        std::cerr << "Invalid value for --delta\n";
        return false;
      }
    }
    else if (arg == "--epsilon")
    {
      if (i + 1 >= argc || !ParseFloatArg(argv[++i], cfg.epsilon))
      {
        std::cerr << "Invalid value for --epsilon\n";
        return false;
      }
    }
    else if (arg == "--subdiv")
    {
      if (i + 1 >= argc || !ParseIntArg(argv[++i], cfg.localSubdiv))
      {
        std::cerr << "Invalid value for --subdiv\n";
        return false;
      }
    }
    else if (arg == "--warmup")
    {
      if (i + 1 >= argc || !ParseUnsignedArg(argv[++i], cfg.warmup))
      {
        std::cerr << "Invalid value for --warmup\n";
        return false;
      }
    }
    else if (arg == "--out")
    {
      if (i + 1 >= argc)
      {
        std::cerr << "Missing value for --out\n";
        return false;
      }
      cfg.outputPath = argv[++i];
    }
    else
    {
      std::cerr << "Unknown argument: " << arg << "\n";
      return false;
    }
  }

  if (cfg.frames == 0)
  {
    std::cerr << "--frames must be greater than 0\n";
    return false;
  }
  if (cfg.dt <= 0.0f)
  {
    std::cerr << "--dt must be greater than 0\n";
    return false;
  }
  if (cfg.delta <= 0.0f)
  {
    std::cerr << "--delta must be greater than 0\n";
    return false;
  }
  if (cfg.epsilon < 0.0f)
  {
    std::cerr << "--epsilon must be non-negative\n";
    return false;
  }
  if (cfg.localSubdiv < 1)
  {
    std::cerr << "--subdiv must be at least 1\n";
    return false;
  }
  return true;
}

static void GLFWErrorCallback(int error, const char *description)
{
  std::cerr << "GLFW error (" << error << "): "
            << (description ? description : "unknown") << "\n";
}

static GLFWwindow *CreateWindowWithContextHints(int width, int height,
                                                const char *title)
{
  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
  glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
  glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
  g_imguiGlslVersion = "#version 460";

  GLFWwindow *window = glfwCreateWindow(width, height, title, nullptr, nullptr);
  if (window)
  {
    return window;
  }

#ifdef __APPLE__
  std::cerr << "Retrying with OpenGL 4.1 context (macOS compatibility).\n";
  glfwDefaultWindowHints();
  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
  glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
  glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
  g_imguiGlslVersion = "#version 410";
  window = glfwCreateWindow(width, height, title, nullptr, nullptr);
#endif

  return window;
}

static std::string ReadTextFile(const std::string &path)
{
  std::ifstream file(path);
  if (!file.is_open())
  {
    std::cerr << "Failed to open file: " << path << "\n";
    return {};
  }
  std::ostringstream ss;
  ss << file.rdbuf();
  return ss.str();
}

static bool ReplaceFirst(std::string &src, const std::string &from,
                         const std::string &to)
{
  const size_t pos = src.find(from);
  if (pos == std::string::npos)
  {
    return false;
  }
  src.replace(pos, from.size(), to);
  return true;
}

static std::string StripLeadingVersionDirective(std::string src)
{
  const size_t firstNonWs = src.find_first_not_of(" \t\r\n");
  if (firstNonWs == std::string::npos || src.compare(firstNonWs, 8, "#version") != 0)
  {
    return src;
  }

  const size_t lineEnd = src.find('\n', firstNonWs);
  if (lineEnd == std::string::npos)
  {
    return {};
  }

  src.erase(firstNonWs, lineEnd - firstNonWs + 1);
  return src;
}

static std::string BuildComputeSource(const std::string &corePath)
{
  std::string core = ReadTextFile(corePath);
  std::string scene =
      ReadTextFile("assets/shaders/compute/scene/cradle.glsl");
  if (core.empty() || scene.empty())
  {
    return {};
  }
  scene = StripLeadingVersionDirective(std::move(scene));
  if (!ReplaceFirst(core, "#include \"scene/cradle.glsl\"", scene))
  {
    std::cerr << "Missing include marker in compute shader: " << corePath
              << "\n";
    return {};
  }
  return core;
}

static std::string BuildTsiUpdateSource()
{
  std::string main = ReadTextFile("assets/shaders/compute/tsi_update.comp");
  std::string interval =
      ReadTextFile("assets/shaders/compute/math/interval.glsl");
  std::string scene =
      ReadTextFile("assets/shaders/compute/scene/cradle.glsl");
  if (main.empty() || interval.empty() || scene.empty())
  {
    return {};
  }
  interval = StripLeadingVersionDirective(std::move(interval));
  scene = StripLeadingVersionDirective(std::move(scene));
  if (!ReplaceFirst(main, "#include \"math/interval.glsl\"", interval))
  {
    std::cerr << "Missing math/interval.glsl include in tsi_update.comp\n";
    return {};
  }
  if (!ReplaceFirst(main, "#include \"scene/cradle.glsl\"", scene))
  {
    std::cerr << "Missing scene/cradle.glsl include in tsi_update.comp\n";
    return {};
  }
  return main;
}

static std::string BuildTsiRenderSource()
{
  std::string main = ReadTextFile("assets/shaders/compute/tsi_render.comp");
  std::string scene =
      ReadTextFile("assets/shaders/compute/scene/cradle.glsl");
  if (main.empty() || scene.empty())
  {
    return {};
  }
  scene = StripLeadingVersionDirective(std::move(scene));
  if (!ReplaceFirst(main, "#include \"scene/cradle.glsl\"", scene))
  {
    std::cerr << "Missing scene include in tsi_render.comp\n";
    return {};
  }
  return main;
}

static GLuint CompileShader(GLenum type, const std::string &src,
                            const std::string &name)
{
  const GLuint shader = glCreateShader(type);
  const char *csrc = src.c_str();
  glShaderSource(shader, 1, &csrc, nullptr);
  glCompileShader(shader);

  GLint ok = 0;
  glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
  if (!ok)
  {
    GLint len = 0;
    glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &len);
    std::string log(len, '\0');
    glGetShaderInfoLog(shader, len, nullptr, log.data());
    std::cerr << "Shader compile failed (" << name << "):\n"
              << log << "\n";
    glDeleteShader(shader);
    return 0;
  }
  return shader;
}

static GLuint LinkProgram(GLuint a, GLuint b = 0)
{
  const GLuint program = glCreateProgram();
  glAttachShader(program, a);
  if (b)
  {
    glAttachShader(program, b);
  }
  glLinkProgram(program);

  GLint ok = 0;
  glGetProgramiv(program, GL_LINK_STATUS, &ok);
  if (!ok)
  {
    GLint len = 0;
    glGetProgramiv(program, GL_INFO_LOG_LENGTH, &len);
    std::string log(len, '\0');
    glGetProgramInfoLog(program, len, nullptr, log.data());
    std::cerr << "Program link failed:\n"
              << log << "\n";
    glDeleteProgram(program);
    return 0;
  }
  return program;
}

static GLuint CompileComputeFile(const std::string &path,
                                 const std::string &label)
{
  const std::string src = ReadTextFile(path);
  if (src.empty())
  {
    return 0;
  }
  const GLuint cs = CompileShader(GL_COMPUTE_SHADER, src, label.c_str());
  if (!cs)
  {
    return 0;
  }
  const GLuint prog = LinkProgram(cs);
  glDeleteShader(cs);
  return prog;
}

static GLuint CompileTsiUpdateProgram()
{
  const std::string src = BuildTsiUpdateSource();
  if (src.empty())
  {
    return 0;
  }
  const GLuint cs =
      CompileShader(GL_COMPUTE_SHADER, src, "tsi_update.comp (spliced)");
  if (!cs)
  {
    return 0;
  }
  const GLuint prog = LinkProgram(cs);
  glDeleteShader(cs);
  return prog;
}

static GLuint CompileTsiRenderProgram()
{
  const std::string src = BuildTsiRenderSource();
  if (src.empty())
  {
    return 0;
  }
  const GLuint cs =
      CompileShader(GL_COMPUTE_SHADER, src, "tsi_render.comp (spliced)");
  if (!cs)
  {
    return 0;
  }
  const GLuint prog = LinkProgram(cs);
  glDeleteShader(cs);
  return prog;
}

static void EnsureTsiGpuObjects()
{
  if (g_tsi.voxelSSBO)
  {
    return;
  }
  glGenBuffers(1, &g_tsi.voxelSSBO);
  glGenBuffers(2, g_tsi.queueBuffers);
  glGenBuffers(1, &g_tsi.queueAtomicSSBO);
  glGenBuffers(1, &g_tsi.memSSBO);
  glGenBuffers(1, &g_tsi.tapeSSBO);
  glGenBuffers(1, &g_tsi.statsSSBO);
  glGenBuffers(1, &g_tsi.uboTsi);
  glGenQueries(2, g_tsi.timerUpdate);
  glGenQueries(2, g_tsi.timerRender);
  glGenQueries(2, g_tsi.legacyTimer);

  const GLsizeiptr voxBytes =
      static_cast<GLsizeiptr>(sizeof(Voxel) * kMaxVoxels);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.voxelSSBO);
  glBufferData(GL_SHADER_STORAGE_BUFFER, voxBytes, nullptr, GL_DYNAMIC_DRAW);

  const GLsizeiptr qBytes =
      static_cast<GLsizeiptr>(sizeof(uint32_t) * kQueueUints);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.queueBuffers[0]);
  glBufferData(GL_SHADER_STORAGE_BUFFER, qBytes, nullptr, GL_DYNAMIC_DRAW);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.queueBuffers[1]);
  glBufferData(GL_SHADER_STORAGE_BUFFER, qBytes, nullptr, GL_DYNAMIC_DRAW);
  uint32_t zeroAtomic = 0;
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.queueAtomicSSBO);
  glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(uint32_t), &zeroAtomic,
               GL_DYNAMIC_DRAW);

  glGenBuffers(1, &g_tsi.processedSSBO);
  const GLsizeiptr procBytes = static_cast<GLsizeiptr>(
      sizeof(uint32_t) * (4 + kProcessedListVids));
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.processedSSBO);
  glBufferData(GL_SHADER_STORAGE_BUFFER, procBytes, nullptr, GL_DYNAMIC_DRAW);

  constexpr uint32_t kTapeBytes = 4u * 1024u * 1024u;
  TsiMemory mem{};
  mem.tape_capacity = kTapeBytes / static_cast<uint32_t>(sizeof(uint32_t));
  mem.voxel_capacity = static_cast<uint32_t>(kMaxVoxels);
  mem.next_voxel_slot = 1;
  mem.input_queue_count = 1;
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.memSSBO);
  glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(TsiMemory), &mem,
               GL_DYNAMIC_DRAW);

  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.tapeSSBO);
  glBufferData(GL_SHADER_STORAGE_BUFFER, static_cast<GLsizeiptr>(kTapeBytes),
               nullptr, GL_DYNAMIC_DRAW);

  const uint32_t statsZero[4] = {0, 0, 0, 0};
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.statsSSBO);
  glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(statsZero), statsZero,
               GL_DYNAMIC_DRAW);

  uint32_t seedQ = 0;
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.queueBuffers[0]);
  glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(uint32_t), &seedQ);

  glBindBuffer(GL_UNIFORM_BUFFER, g_tsi.uboTsi);
  glBufferData(GL_UNIFORM_BUFFER, sizeof(TsiUniforms), nullptr,
               GL_DYNAMIC_DRAW);

  glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
  glBindBuffer(GL_UNIFORM_BUFFER, 0);

  Voxel root{};
  root.x = {-6.0f, 6.0f};
  root.y = {-2.0f, 6.0f};
  root.z = {-6.0f, 6.0f};
  root.t = 0.0f;
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.voxelSSBO);
  glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(Voxel), &root);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
}

static void ResetTsiState()
{
  EnsureTsiGpuObjects();

  constexpr uint32_t kTapeBytes = 4u * 1024u * 1024u;
  TsiMemory mem{};
  mem.tape_capacity = kTapeBytes / static_cast<uint32_t>(sizeof(uint32_t));
  mem.voxel_capacity = static_cast<uint32_t>(kMaxVoxels);
  mem.next_voxel_slot = 1;
  mem.input_queue_count = 1;
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.memSSBO);
  glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(TsiMemory), &mem);

  const uint32_t statsZero[4] = {0, 0, 0, 0};
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.statsSSBO);
  glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(statsZero), statsZero);

  const uint32_t queueZero[2] = {0, 0};
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.queueBuffers[0]);
  glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(queueZero), queueZero);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.queueBuffers[1]);
  glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(queueZero), queueZero);

  const uint32_t zeroAtomic = 0;
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.queueAtomicSSBO);
  glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(uint32_t), &zeroAtomic);

  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.processedSSBO);
  glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(uint32_t), &zeroAtomic);

  Voxel root{};
  root.x = {-6.0f, 6.0f};
  root.y = {-2.0f, 6.0f};
  root.z = {-6.0f, 6.0f};
  root.t = 0.0f;
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.voxelSSBO);
  glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(Voxel), &root);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

  g_tsiQueueInputIsA = true;
  g_tsiLastOutQueueCount = 1;
  g_tsi.timerFrame = 0;
  g_tsi.legacyTimerFrame = 0;
  g_tsiPerf = {};
  g_cachedLegacyComputeMs = 0.0f;
  g_hudSmooth = {};
}

static void DestroyTsiGpuObjects()
{
  if (g_tsi.timerUpdate[0])
  {
    glDeleteQueries(2, g_tsi.timerUpdate);
    glDeleteQueries(2, g_tsi.timerRender);
    glDeleteQueries(2, g_tsi.legacyTimer);
    g_tsi.timerUpdate[0] = g_tsi.timerUpdate[1] = 0;
    g_tsi.timerRender[0] = g_tsi.timerRender[1] = 0;
    g_tsi.legacyTimer[0] = g_tsi.legacyTimer[1] = 0;
  }
  if (g_tsi.voxelSSBO)
  {
    glDeleteBuffers(1, &g_tsi.voxelSSBO);
    g_tsi.voxelSSBO = 0;
  }
  if (g_tsi.queueBuffers[0])
  {
    glDeleteBuffers(2, g_tsi.queueBuffers);
    g_tsi.queueBuffers[0] = g_tsi.queueBuffers[1] = 0;
  }
  if (g_tsi.queueAtomicSSBO)
  {
    glDeleteBuffers(1, &g_tsi.queueAtomicSSBO);
    g_tsi.queueAtomicSSBO = 0;
  }
  if (g_tsi.memSSBO)
  {
    glDeleteBuffers(1, &g_tsi.memSSBO);
    g_tsi.memSSBO = 0;
  }
  if (g_tsi.tapeSSBO)
  {
    glDeleteBuffers(1, &g_tsi.tapeSSBO);
    g_tsi.tapeSSBO = 0;
  }
  if (g_tsi.statsSSBO)
  {
    glDeleteBuffers(1, &g_tsi.statsSSBO);
    g_tsi.statsSSBO = 0;
  }
  if (g_tsi.processedSSBO)
  {
    glDeleteBuffers(1, &g_tsi.processedSSBO);
    g_tsi.processedSSBO = 0;
  }
  if (g_tsi.uboTsi)
  {
    glDeleteBuffers(1, &g_tsi.uboTsi);
    g_tsi.uboTsi = 0;
  }
}

static void ClearTsiStatsBuffer()
{
  const uint32_t z[4] = {0, 0, 0, 0};
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.statsSSBO);
  glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(z), z);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
}

static void ClearQueueAtomic()
{
  const uint32_t z = 0;
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.queueAtomicSSBO);
  glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(uint32_t), &z);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
}

static void ClearProcessedList()
{
  const uint32_t z = 0;
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.processedSSBO);
  glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(uint32_t), &z);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
}

static void FillLinearQueueIndices(GLuint buffer, uint32_t count)
{
  if (count == 0)
  {
    return;
  }
  std::vector<uint32_t> q(count);
  for (uint32_t i = 0; i < count; ++i)
  {
    q[i] = i;
  }
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
  glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
                  static_cast<GLsizeiptr>(sizeof(uint32_t) * count), q.data());
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
}

static void UploadTsiUniformBlock(uint32_t inputQueueCount)
{
  TsiUniforms u{};
  u.time = g_runtime.time;
  u.dt = g_runtime.deltaTime;
  u.delta = g_tsiParams.delta;
  u.epsilon = g_tsiParams.epsilon;
  u.resolution_x = static_cast<uint32_t>(g_runtime.width);
  u.resolution_y = static_cast<uint32_t>(g_runtime.height);
  u.localsubdiv = static_cast<uint32_t>(g_tsiParams.localSubdiv);
  u.flags = 0;
  if (g_fullRecompute)
  {
    u.flags |= tsi_flags::kFullStructureUpdate;
  }
  if (g_highlightUpdates)
  {
    u.flags |= tsi_flags::kHighlightUpdatedVoxels;
  }
  u.input_queue_count = inputQueueCount;
  u.queue_cap = static_cast<uint32_t>(kQueueUints);

  const float aspect =
      static_cast<float>(g_runtime.width) /
      static_cast<float>(std::max(g_runtime.height, 1));
  const glm::mat4 proj = glm::perspective(
      glm::radians(g_camera.fov), aspect, 0.1f, 200.0f);
  const glm::vec3 at = g_camera.position + CameraFront();
  const glm::mat4 view = glm::lookAt(g_camera.position, at,
                                     glm::vec3(0.0f, 1.0f, 0.0f));
  const glm::mat4 invVP = glm::inverse(proj * view);
  std::memcpy(u.view, glm::value_ptr(invVP), sizeof(u.view));

  glBindBuffer(GL_UNIFORM_BUFFER, g_tsi.uboTsi);
  glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof(TsiUniforms), &u);
  glBindBuffer(GL_UNIFORM_BUFFER, 0);
}

static void ResolveTsiGpuTimers()
{
  if (g_tsi.timerFrame == 0)
  {
    return;
  }
  const int readIdx = (g_tsi.timerFrame - 1) % 2;
  GLuint64 elapsedUpdate = 0;
  GLuint64 elapsedRender = 0;
  glGetQueryObjectui64v(g_tsi.timerUpdate[readIdx], GL_QUERY_RESULT,
                        &elapsedUpdate);
  glGetQueryObjectui64v(g_tsi.timerRender[readIdx], GL_QUERY_RESULT,
                        &elapsedRender);
  g_tsiPerf.updateMs = static_cast<float>(elapsedUpdate) / 1.0e6f;
  g_tsiPerf.renderMs = static_cast<float>(elapsedRender) / 1.0e6f;
}

static void BindTsiStorageForUpdate(GLuint queueIn, GLuint queueOut)
{
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, g_tsi.voxelSSBO);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, queueIn);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, g_tsi.memSSBO);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, g_tsi.tapeSSBO);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, g_tsi.statsSSBO);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, queueOut);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, g_tsi.queueAtomicSSBO);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 8, g_tsi.processedSSBO);
  glBindBufferBase(GL_UNIFORM_BUFFER, 4, g_tsi.uboTsi);
}

static void BindTsiStorageForRender()
{
  const GLuint qIn =
      g_tsiQueueInputIsA ? g_tsi.queueBuffers[0] : g_tsi.queueBuffers[1];
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, g_tsi.voxelSSBO);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, qIn);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, g_tsi.memSSBO);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, g_tsi.tapeSSBO);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 8, g_tsi.processedSSBO);
  glBindBufferBase(GL_UNIFORM_BUFFER, 4, g_tsi.uboTsi);
}

static void DispatchTsiFrame(bool resolveCurrentFrame = false)
{
  if (!g_glDispatchCompute || !g_glBindImageTexture || !g_glMemoryBarrier)
  {
    return;
  }
  ClearTsiStatsBuffer();
  ClearQueueAtomic();
  ClearProcessedList();

  uint32_t slotRead = 1;
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.memSSBO);
  glGetBufferSubData(GL_SHADER_STORAGE_BUFFER,
                     static_cast<GLintptr>(offsetof(TsiMemory, next_voxel_slot)),
                     sizeof(uint32_t), &slotRead);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
  slotRead = std::max(slotRead, 1u);
  const uint32_t visitCount = std::min(slotRead, static_cast<uint32_t>(kMaxVoxels));

  GLuint queueIn = 0;
  GLuint queueOut = 0;
  uint32_t inputCount = 1;

  if (g_fullRecompute)
  {
    queueIn = g_tsi.queueBuffers[0];
    queueOut = g_tsi.queueBuffers[1];
    inputCount = visitCount;
    FillLinearQueueIndices(queueIn, visitCount);
  }
  else
  {
    queueIn = g_tsiQueueInputIsA ? g_tsi.queueBuffers[0] : g_tsi.queueBuffers[1];
    queueOut = g_tsiQueueInputIsA ? g_tsi.queueBuffers[1] : g_tsi.queueBuffers[0];
    inputCount = std::max(1u, g_tsiLastOutQueueCount);
  }

  UploadTsiUniformBlock(inputCount);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.memSSBO);
  glBufferSubData(GL_SHADER_STORAGE_BUFFER,
                  static_cast<GLintptr>(offsetof(TsiMemory, input_queue_count)),
                  sizeof(uint32_t), &inputCount);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

  BindTsiStorageForUpdate(queueIn, queueOut);

  ResolveTsiGpuTimers();

  const int w = g_tsi.timerFrame % 2;

  glUseProgram(g_tsi.updateProgram);
  glBeginQuery(GL_TIME_ELAPSED, g_tsi.timerUpdate[w]);
  const GLuint updateGroupsX = static_cast<GLuint>(
      std::max(1u, (inputCount + 63u) / 64u));
  g_glDispatchCompute(updateGroupsX, 1, 1);
  glEndQuery(GL_TIME_ELAPSED);
  g_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

  BindTsiStorageForRender();

  glUseProgram(g_tsi.renderProgram);
  g_glBindImageTexture(0, g_gl.outputTexture, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                       GL_RGBA32F);
  glBeginQuery(GL_TIME_ELAPSED, g_tsi.timerRender[w]);
  const GLuint groupsX = static_cast<GLuint>((g_runtime.width + 15) / 16);
  const GLuint groupsY = static_cast<GLuint>((g_runtime.height + 15) / 16);
  g_glDispatchCompute(groupsX, groupsY, 1);
  glEndQuery(GL_TIME_ELAPSED);
  g_glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

  glUseProgram(0);

  if (resolveCurrentFrame)
  {
    GLuint64 elapsedUpdate = 0;
    GLuint64 elapsedRender = 0;
    glGetQueryObjectui64v(g_tsi.timerUpdate[w], GL_QUERY_RESULT, &elapsedUpdate);
    glGetQueryObjectui64v(g_tsi.timerRender[w], GL_QUERY_RESULT, &elapsedRender);
    g_tsiPerf.updateMs = static_cast<float>(elapsedUpdate) / 1.0e6f;
    g_tsiPerf.renderMs = static_cast<float>(elapsedRender) / 1.0e6f;
  }

  uint32_t outQueueCount = 0;
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.queueAtomicSSBO);
  glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(uint32_t),
                     &outQueueCount);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

  uint32_t stats[4] = {};
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.statsSSBO);
  glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(stats), stats);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
  g_tsiPerf.activeVoxels = stats[0];
  g_tsiPerf.refineOverEpsilon = stats[1];
  g_tsiPerf.splits = stats[2];
  g_tsiPerf.queueOutput = outQueueCount;

  uint32_t slots = visitCount;
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_tsi.memSSBO);
  glGetBufferSubData(GL_SHADER_STORAGE_BUFFER,
                     static_cast<GLintptr>(offsetof(TsiMemory, next_voxel_slot)),
                     sizeof(uint32_t), &slots);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
  g_tsiPerf.voxelSlots = slots;

  if (!g_fullRecompute)
  {
    g_tsiQueueInputIsA = !g_tsiQueueInputIsA;
    if (outQueueCount == 0)
    {
      uint32_t seed = 0;
      const GLuint nextIn = g_tsiQueueInputIsA ? g_tsi.queueBuffers[0]
                                               : g_tsi.queueBuffers[1];
      glBindBuffer(GL_SHADER_STORAGE_BUFFER, nextIn);
      glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(uint32_t), &seed);
      g_tsiLastOutQueueCount = 1;
    }
    else
    {
      g_tsiLastOutQueueCount = outQueueCount;
    }
  }
  else
  {
    g_tsiLastOutQueueCount = std::max(1u, outQueueCount);
  }

  g_tsi.timerFrame++;
}

static bool WriteBenchmarkCsv(const BenchmarkConfig &cfg,
                              const BenchmarkSummary &summary)
{
  std::ofstream out(cfg.outputPath);
  if (!out.is_open())
  {
    std::cerr << "Failed to write benchmark CSV: " << cfg.outputPath << "\n";
    return false;
  }

  out << "mode,frame,update_ms,render_ms,total_ms\n";
  for (const BenchmarkRow &row : summary.rows)
  {
    out << BenchmarkPassName(row.pass) << "," << row.frame << "," << row.updateMs
        << "," << row.renderMs << "," << row.totalMs << "\n";
  }
  return true;
}

static bool RunBenchmarkPass(const BenchmarkConfig &cfg, BenchmarkPass pass,
                             BenchmarkSummary &summary)
{
  ResetTsiState();
  g_runtime.time = 0.0f;
  g_runtime.deltaTime = cfg.dt;
  g_runtime.fixedDelta = cfg.dt;
  g_runtime.paused = false;
  g_renderMode = RenderMode::TsiTwoPass;
  g_fullRecompute = (pass == BenchmarkPass::FullVisit);
  g_highlightUpdates = false;

  const uint32_t totalFrames = cfg.warmup + cfg.frames;
  for (uint32_t frame = 0; frame < totalFrames; ++frame)
  {
    if (glfwWindowShouldClose(g_window))
    {
      return false;
    }
    glfwPollEvents();
    g_runtime.deltaTime = cfg.dt;
    g_runtime.time += cfg.dt;
    DispatchTsiFrame(true);

    if (frame < cfg.warmup)
    {
      continue;
    }

    BenchmarkRow row{};
    row.pass = pass;
    row.frame = frame - cfg.warmup;
    row.updateMs = g_tsiPerf.updateMs;
    row.renderMs = g_tsiPerf.renderMs;
    row.totalMs = row.updateMs + row.renderMs;
    summary.rows.push_back(row);
    if (pass == BenchmarkPass::FullVisit)
    {
      summary.fullVisitTotalMs += row.totalMs;
    }
    else
    {
      summary.incrementalTotalMs += row.totalMs;
    }
  }

  return true;
}

static bool RunBenchmark(const BenchmarkConfig &cfg)
{
  BenchmarkSummary summary{};
  if (!RunBenchmarkPass(cfg, BenchmarkPass::FullVisit, summary))
  {
    return false;
  }
  if (!RunBenchmarkPass(cfg, BenchmarkPass::Incremental, summary))
  {
    return false;
  }

  if (summary.incrementalTotalMs > 1e-5f)
  {
    summary.totalSpeedup = summary.fullVisitTotalMs / summary.incrementalTotalMs;
  }

  float ratioSum = 0.0f;
  uint32_t ratioCount = 0;
  for (uint32_t i = 0; i < cfg.frames; ++i)
  {
    const BenchmarkRow &fullRow = summary.rows[i];
    const BenchmarkRow &incRow = summary.rows[cfg.frames + i];
    if (incRow.totalMs > 1e-5f)
    {
      ratioSum += fullRow.totalMs / incRow.totalMs;
      ++ratioCount;
    }
  }
  if (ratioCount > 0)
  {
    summary.avgPerFrameSpeedup = ratioSum / static_cast<float>(ratioCount);
  }

  if (!WriteBenchmarkCsv(cfg, summary))
  {
    return false;
  }

  std::cout << "Benchmark summary\n";
  std::cout << "  full_visit_total_ms=" << summary.fullVisitTotalMs << "\n";
  std::cout << "  incremental_total_ms=" << summary.incrementalTotalMs << "\n";
  std::cout << "  total_speedup=" << summary.totalSpeedup << "\n";
  std::cout << "  avg_per_frame_speedup=" << summary.avgPerFrameSpeedup << "\n";
  std::cout << "  csv=" << cfg.outputPath << "\n";
  return true;
}

static bool RebuildPrograms()
{
  const std::string compSrc =
      BuildComputeSource("assets/shaders/compute/core.comp");
  const std::string vertSrc = ReadTextFile("assets/shaders/display.vert");
  const std::string fragSrc = ReadTextFile("assets/shaders/display.frag");
  if (compSrc.empty() || vertSrc.empty() || fragSrc.empty())
  {
    return false;
  }

  const GLuint comp = CompileShader(GL_COMPUTE_SHADER, compSrc, "core.comp");
  if (!comp)
  {
    return false;
  }
  const GLuint vert = CompileShader(GL_VERTEX_SHADER, vertSrc, "display.vert");
  if (!vert)
  {
    glDeleteShader(comp);
    return false;
  }
  const GLuint frag =
      CompileShader(GL_FRAGMENT_SHADER, fragSrc, "display.frag");
  if (!frag)
  {
    glDeleteShader(comp);
    glDeleteShader(vert);
    return false;
  }

  const GLuint newCompProgram = LinkProgram(comp);
  const GLuint newGfxProgram = LinkProgram(vert, frag);
  glDeleteShader(comp);
  glDeleteShader(vert);
  glDeleteShader(frag);
  if (!newCompProgram || !newGfxProgram)
  {
    if (newCompProgram)
    {
      glDeleteProgram(newCompProgram);
    }
    if (newGfxProgram)
    {
      glDeleteProgram(newGfxProgram);
    }
    return false;
  }

  if (g_gl.computeProgram)
  {
    glDeleteProgram(g_gl.computeProgram);
  }
  if (g_gl.graphicsProgram)
  {
    glDeleteProgram(g_gl.graphicsProgram);
  }
  g_gl.computeProgram = newCompProgram;
  g_gl.graphicsProgram = newGfxProgram;

  if (g_tsi.updateProgram)
  {
    glDeleteProgram(g_tsi.updateProgram);
    g_tsi.updateProgram = 0;
  }
  if (g_tsi.renderProgram)
  {
    glDeleteProgram(g_tsi.renderProgram);
    g_tsi.renderProgram = 0;
  }
  g_tsi.updateProgram = CompileTsiUpdateProgram();
  g_tsi.renderProgram = CompileTsiRenderProgram();
  if (!g_tsi.updateProgram || !g_tsi.renderProgram)
  {
    std::cerr << "TSI compute shader build failed.\n";
    return false;
  }

  std::cout << "Shaders reloaded successfully.\n";
  return true;
}

static void EnsureOutputTextureSize(int width, int height)
{
  if (!g_gl.outputTexture)
  {
    glGenTextures(1, &g_gl.outputTexture);
  }
  glBindTexture(GL_TEXTURE_2D, g_gl.outputTexture);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, width, height, 0, GL_RGBA,
               GL_FLOAT, nullptr);
  glBindTexture(GL_TEXTURE_2D, 0);
}

static void SetupFullscreenQuad()
{
  const float quadVertices[] = {
      -1.0f,
      -1.0f,
      0.0f,
      0.0f,
      1.0f,
      -1.0f,
      1.0f,
      0.0f,
      -1.0f,
      1.0f,
      0.0f,
      1.0f,
      1.0f,
      1.0f,
      1.0f,
      1.0f,
  };

  glGenVertexArrays(1, &g_gl.quadVAO);
  glGenBuffers(1, &g_gl.quadVBO);
  glBindVertexArray(g_gl.quadVAO);
  glBindBuffer(GL_ARRAY_BUFFER, g_gl.quadVBO);
  glBufferData(GL_ARRAY_BUFFER, sizeof(quadVertices), quadVertices,
               GL_STATIC_DRAW);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float),
                        reinterpret_cast<void *>(0));
  glEnableVertexAttribArray(1);
  glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float),
                        reinterpret_cast<void *>(2 * sizeof(float)));
  glBindBuffer(GL_ARRAY_BUFFER, 0);
  glBindVertexArray(0);
}

static glm::vec3 CameraFront()
{
  const float yawRad = glm::radians(g_camera.yaw);
  const float pitchRad = glm::radians(g_camera.pitch);
  glm::vec3 front;
  front.x = cosf(yawRad) * cosf(pitchRad);
  front.y = sinf(pitchRad);
  front.z = sinf(yawRad) * cosf(pitchRad);
  return glm::normalize(front);
}

static void FramebufferSizeCallback(GLFWwindow *, int width, int height)
{
  g_runtime.width = std::max(width, 1);
  g_runtime.height = std::max(height, 1);
  glViewport(0, 0, g_runtime.width, g_runtime.height);
  EnsureOutputTextureSize(g_runtime.width, g_runtime.height);
}

static void KeyCallback(GLFWwindow *window, int key, int, int action, int)
{
  if (action != GLFW_PRESS)
  {
    return;
  }
  if (key == GLFW_KEY_ESCAPE)
  {
    glfwSetWindowShouldClose(window, GLFW_TRUE);
  }
  else if (key == GLFW_KEY_R)
  {
    g_runtime.requestReload = true;
  }
  else if (key == GLFW_KEY_TAB)
  {
    g_runtime.captureMouse = !g_runtime.captureMouse;
    glfwSetInputMode(window, GLFW_CURSOR,
                     g_runtime.captureMouse ? GLFW_CURSOR_DISABLED
                                            : GLFW_CURSOR_NORMAL);
    g_runtime.firstMouse = true;
  }
  else if (key == GLFW_KEY_P)
  {
    g_runtime.paused = !g_runtime.paused;
  }
  else if (key == GLFW_KEY_V)
  {
    g_runtime.vsync = !g_runtime.vsync;
    glfwSwapInterval(g_runtime.vsync ? 1 : 0);
  }
}

static void MouseMoveCallback(GLFWwindow *, double xpos, double ypos)
{
  if (!g_runtime.captureMouse)
  {
    return;
  }
  if (g_runtime.firstMouse)
  {
    g_runtime.lastMouseX = xpos;
    g_runtime.lastMouseY = ypos;
    g_runtime.firstMouse = false;
  }
  const float xoff = static_cast<float>(xpos - g_runtime.lastMouseX);
  const float yoff = static_cast<float>(g_runtime.lastMouseY - ypos);
  g_runtime.lastMouseX = xpos;
  g_runtime.lastMouseY = ypos;

  g_camera.yaw += xoff * g_camera.mouseSensitivity;
  g_camera.pitch += yoff * g_camera.mouseSensitivity;
  g_camera.pitch = glm::clamp(g_camera.pitch, -89.0f, 89.0f);
}

static void ScrollCallback(GLFWwindow *, double, double yoffset)
{
  g_camera.fov = glm::clamp(g_camera.fov - static_cast<float>(yoffset) * 2.0f, 30.0f, 110.0f);
}

static void ProcessMovement(GLFWwindow *window)
{
  const glm::vec3 front = CameraFront();
  const glm::vec3 right = glm::normalize(glm::cross(front, glm::vec3(0, 1, 0)));
  const glm::vec3 up = glm::vec3(0, 1, 0);
  const float speed = g_camera.moveSpeed * g_runtime.deltaTime;

  if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
    g_camera.position += front * speed;
  if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
    g_camera.position -= front * speed;
  if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
    g_camera.position -= right * speed;
  if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
    g_camera.position += right * speed;
  if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS)
    g_camera.position -= up * speed;
  if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS)
    g_camera.position += up * speed;
}

static void DispatchCompute()
{
  if (!g_glDispatchCompute || !g_glBindImageTexture || !g_glMemoryBarrier)
  {
    return;
  }
  if (g_tsi.legacyTimerFrame > 0)
  {
    GLuint64 elapsed = 0;
    glGetQueryObjectui64v(
        g_tsi.legacyTimer[(g_tsi.legacyTimerFrame - 1) % 2], GL_QUERY_RESULT,
        &elapsed);
    g_cachedLegacyComputeMs = static_cast<float>(elapsed) / 1.0e6f;
  }

  glUseProgram(g_gl.computeProgram);

  glUniform1f(glGetUniformLocation(g_gl.computeProgram, "iTime"), g_runtime.time);
  glUniform1f(glGetUniformLocation(g_gl.computeProgram, "iTimeDelta"),
              g_runtime.deltaTime);
  glUniform2i(glGetUniformLocation(g_gl.computeProgram, "uResolution"),
              g_runtime.width, g_runtime.height);
  glUniform3f(glGetUniformLocation(g_gl.computeProgram, "uCameraPos"),
              g_camera.position.x, g_camera.position.y, g_camera.position.z);
  const glm::vec3 front = CameraFront();
  glUniform3f(glGetUniformLocation(g_gl.computeProgram, "uCameraFront"),
              front.x, front.y, front.z);
  glUniform1f(glGetUniformLocation(g_gl.computeProgram, "uCameraFov"), g_camera.fov);

  g_glBindImageTexture(0, g_gl.outputTexture, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                       GL_RGBA32F);
  const GLuint groupsX = static_cast<GLuint>((g_runtime.width + 15) / 16);
  const GLuint groupsY = static_cast<GLuint>((g_runtime.height + 15) / 16);
  const int qw = g_tsi.legacyTimerFrame % 2;
  glBeginQuery(GL_TIME_ELAPSED, g_tsi.legacyTimer[qw]);
  g_glDispatchCompute(groupsX, groupsY, 1);
  glEndQuery(GL_TIME_ELAPSED);
  g_glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
  g_tsi.legacyTimerFrame++;
}

static void DrawFullscreenQuad()
{
  glUseProgram(g_gl.graphicsProgram);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, g_gl.outputTexture);
  glUniform1i(glGetUniformLocation(g_gl.graphicsProgram, "uOutputTex"), 0);
  glBindVertexArray(g_gl.quadVAO);
  glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
  glBindVertexArray(0);
}

int main(int argc, char **argv)
{
  BenchmarkConfig benchmarkCfg;
  if (!ParseBenchmarkArgs(argc, argv, benchmarkCfg))
  {
    return 1;
  }

  glfwSetErrorCallback(GLFWErrorCallback);
  if (!glfwInit())
  {
    std::cerr << "Failed to initialize GLFW.\n";
    return 1;
  }

  g_window = CreateWindowWithContextHints(g_runtime.width, g_runtime.height,
                                          "TemporalSetInversion-OpenGL");
  if (!g_window)
  {
    std::cerr << "Failed to create window.\n";
    glfwTerminate();
    return 1;
  }
  glfwMakeContextCurrent(g_window);
  glfwSwapInterval(1);

  if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress)))
  {
    std::cerr << "Failed to initialize GLAD.\n";
    glfwDestroyWindow(g_window);
    glfwTerminate();
    return 1;
  }

  GLint glMajor = 0;
  GLint glMinor = 0;
  glGetIntegerv(GL_MAJOR_VERSION, &glMajor);
  glGetIntegerv(GL_MINOR_VERSION, &glMinor);
  if (glMajor < 4 || (glMajor == 4 && glMinor < 3))
  {
    const GLubyte *version = glGetString(GL_VERSION);
    std::cerr << "OpenGL 4.3+ is required for compute shaders. Detected: "
              << (version ? reinterpret_cast<const char *>(version) : "unknown")
              << "\n";
  }

  g_glDispatchCompute = reinterpret_cast<DispatchComputeFn>(
      glfwGetProcAddress("glDispatchCompute"));
  g_glBindImageTexture = reinterpret_cast<BindImageTextureFn>(
      glfwGetProcAddress("glBindImageTexture"));
  g_glMemoryBarrier =
      reinterpret_cast<MemoryBarrierFn>(glfwGetProcAddress("glMemoryBarrier"));

  glfwSetFramebufferSizeCallback(g_window, FramebufferSizeCallback);
  glfwSetKeyCallback(g_window, KeyCallback);
  glfwSetCursorPosCallback(g_window, MouseMoveCallback);
  glfwSetScrollCallback(g_window, ScrollCallback);
  glfwSetInputMode(g_window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImGui::StyleColorsDark();
  ImGui_ImplGlfw_InitForOpenGL(g_window, true);
  ImGui_ImplOpenGL3_Init(g_imguiGlslVersion.c_str());

  glViewport(0, 0, g_runtime.width, g_runtime.height);
  EnsureOutputTextureSize(g_runtime.width, g_runtime.height);
  SetupFullscreenQuad();
  EnsureTsiGpuObjects();
  if (!RebuildPrograms())
  {
    std::cerr << "Initial shader build failed.\n";
  }

  if (benchmarkCfg.enabled)
  {
    g_tsiParams.delta = benchmarkCfg.delta;
    g_tsiParams.epsilon = benchmarkCfg.epsilon;
    g_tsiParams.localSubdiv = benchmarkCfg.localSubdiv;
    glfwSwapInterval(0);
    const bool ok = RunBenchmark(benchmarkCfg);

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    if (g_gl.computeProgram)
    {
      glDeleteProgram(g_gl.computeProgram);
    }
    if (g_gl.graphicsProgram)
    {
      glDeleteProgram(g_gl.graphicsProgram);
    }
    if (g_tsi.updateProgram)
    {
      glDeleteProgram(g_tsi.updateProgram);
    }
    if (g_tsi.renderProgram)
    {
      glDeleteProgram(g_tsi.renderProgram);
    }
    DestroyTsiGpuObjects();
    if (g_gl.outputTexture)
      glDeleteTextures(1, &g_gl.outputTexture);
    if (g_gl.quadVBO)
      glDeleteBuffers(1, &g_gl.quadVBO);
    if (g_gl.quadVAO)
      glDeleteVertexArrays(1, &g_gl.quadVAO);

    glfwDestroyWindow(g_window);
    glfwTerminate();
    return ok ? 0 : 1;
  }

  float lastFrame = static_cast<float>(glfwGetTime());
  while (!glfwWindowShouldClose(g_window))
  {
    glfwPollEvents();

    const float now = static_cast<float>(glfwGetTime());
    const float frameDelta = now - lastFrame;
    g_runtime.deltaTime = frameDelta;
    lastFrame = now;
    if (!g_runtime.paused)
    {
      g_runtime.time += g_runtime.deltaTime;
    }
    else
    {
      // g_runtime.deltaTime = g_runtime.fixedDelta;
      g_runtime.deltaTime = 0.0f; // pauses temporal motion
    }

    if (g_runtime.requestReload)
    {
      RebuildPrograms();
      g_runtime.requestReload = false;
    }

    ProcessMovement(g_window);
    if (g_renderMode == RenderMode::LegacySphereTrace)
    {
      DispatchCompute();
    }
    else
    {
      DispatchTsiFrame();
    }
    UpdateHudSmoothing(frameDelta);

    glClearColor(0.03f, 0.03f, 0.05f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    DrawFullscreenQuad();

    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    ImGui::SetNextWindowPos(ImVec2(12.0f, 12.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowBgAlpha(0.92f);
    ImGui::Begin("Demo", nullptr,
                 ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoTitleBar);

    if (!g_showAdvancedHud)
    {
      ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,
                          ImVec2(8.0f, 6.0f));
      ImGui::SetWindowFontScale(1.15f);
      ImGui::Text("GPU Legacy (compute):  %.2f ms", g_cachedLegacyComputeMs);
      ImGui::Text("GPU Legacy avg:        %.2f ms", g_hudSmooth.legacyComputeMs);
      ImGui::Text("GPU TSI (update pass): %.2f ms", g_tsiPerf.updateMs);
      ImGui::Text("GPU TSI avg:           %.2f ms", g_hudSmooth.tsiUpdateMs);
      if (g_renderMode == RenderMode::TsiTwoPass)
      {
        ImGui::Text("Live ratio @ delta=%.4f: %.2fx", g_tsiParams.delta,
                    CurrentSpeedup());
      }
      if (g_renderMode == RenderMode::TsiTwoPass)
      {
        ImGui::Text("Voxels updated (TSI):  %u", g_tsiPerf.activeVoxels);
        ImGui::Text("Voxels updated avg:    %.0f", g_hudSmooth.activeVoxels);
      }
      else
      {
        ImGui::Text("Voxels updated (TSI):  %u (last TSI run)",
                    g_tsiPerf.activeVoxels);
        ImGui::Text("Voxels updated avg:    %.0f", g_hudSmooth.activeVoxels);
      }
      ImGui::Separator();
      ImGui::Checkbox("Red = updated regions", &g_highlightUpdates);
      int mode = static_cast<int>(g_renderMode);
      if (ImGui::Combo("Mode", &mode,
                       "Legacy (reference)\0TSI pipeline\0\0"))
      {
        g_renderMode = static_cast<RenderMode>(mode);
      }
      if (g_renderMode == RenderMode::TsiTwoPass)
      {
        ImGui::Checkbox("TSI: visit every voxel / frame", &g_fullRecompute);
      }
      ImGui::SetWindowFontScale(1.0f);
      ImGui::PopStyleVar();
      ImGui::TextDisabled(
          "Tip: switch Mode once to refresh both GPU lines; TAB mouse; V vsync");
      if (ImGui::Button("Advanced settings"))
      {
        g_showAdvancedHud = true;
      }
    }
    else
    {
      if (ImGui::Button("Back to simple"))
      {
        g_showAdvancedHud = false;
      }
      ImGui::Separator();
      ImGui::Text("Time: %.2f  dt: %.2f ms", g_runtime.time,
                  g_runtime.deltaTime * 1000.0f);
      ImGui::Text("WASD move  Q/E up  mouse look  TAB cursor  P pause");
      ImGui::Text("R reload shaders  V vsync");
      ImGui::SliderFloat("Move speed", &g_camera.moveSpeed, 0.25f, 20.0f);
      ImGui::SliderFloat("FOV", &g_camera.fov, 30.0f, 110.0f);
      const char *modeLabels[] = {"Legacy", "TSI"};
      int mode = static_cast<int>(g_renderMode);
      if (ImGui::Combo("Mode##adv", &mode, modeLabels,
                       IM_ARRAYSIZE(modeLabels)))
      {
        g_renderMode = static_cast<RenderMode>(mode);
      }
      ImGui::Checkbox("Red updated voxels", &g_highlightUpdates);
      if (g_renderMode == RenderMode::TsiTwoPass)
      {
        ImGui::Checkbox("Full voxel visit (baseline)", &g_fullRecompute);
        ImGui::Text("TSI render GPU: %.2f ms", g_tsiPerf.renderMs);
        ImGui::Text("TSI render GPU avg: %.2f ms", g_hudSmooth.tsiRenderMs);
        ImGui::Text("TSI total avg: %.2f ms", CurrentTsiAvgMs());
        ImGui::Text("Live ratio @ delta=%.4f: %.2fx", g_tsiParams.delta,
                    CurrentSpeedup());
        ImGui::Text("Over epsilon: %u  Splits: %u  Queue out: %u  Slots: %u",
                    g_tsiPerf.refineOverEpsilon, g_tsiPerf.splits,
                    g_tsiPerf.queueOutput, g_tsiPerf.voxelSlots);
        ImGui::Text("Averages: over %.0f  splits %.0f  queue %.0f  slots %.0f",
                    g_hudSmooth.overEpsilon, g_hudSmooth.splits,
                    g_hudSmooth.queueOutput, g_hudSmooth.voxelSlots);
        ImGui::SliderFloat("epsilon", &g_tsiParams.epsilon, 0.0005f, 0.5f,
                           "%.4f");
        ImGui::SliderFloat("delta (min cell)", &g_tsiParams.delta, 0.0001f,
                           0.25f, "%.4f");
        ImGui::SliderInt("grid / axis", &g_tsiParams.localSubdiv, 1, 32);
      }
    }
    ImGui::End();
    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

    glfwSwapBuffers(g_window);
  }

  ImGui_ImplOpenGL3_Shutdown();
  ImGui_ImplGlfw_Shutdown();
  ImGui::DestroyContext();

  if (g_gl.computeProgram)
  {
    glDeleteProgram(g_gl.computeProgram);
  }
  if (g_gl.graphicsProgram)
  {
    glDeleteProgram(g_gl.graphicsProgram);
  }
  if (g_tsi.updateProgram)
  {
    glDeleteProgram(g_tsi.updateProgram);
  }
  if (g_tsi.renderProgram)
  {
    glDeleteProgram(g_tsi.renderProgram);
  }
  DestroyTsiGpuObjects();
  if (g_gl.outputTexture)
    glDeleteTextures(1, &g_gl.outputTexture);
  if (g_gl.quadVBO)
    glDeleteBuffers(1, &g_gl.quadVBO);
  if (g_gl.quadVAO)
    glDeleteVertexArrays(1, &g_gl.quadVAO);

  glfwDestroyWindow(g_window);
  glfwTerminate();
  return 0;
}
