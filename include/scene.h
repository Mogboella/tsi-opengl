#pragma once

enum class SceneId
{
  SponzaBlob = 3,
  Newtoncradle = 4,
  PianoWave = 5,
  Spaghetti = 9,
};

struct SceneSettings
{
  SceneId scene = SceneId::Newtoncradle;
  float timeScale = 1.0f;
};
