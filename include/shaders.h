#pragma once
#include <string>

using std::string;

class Shaders {
public:
  bool loadGraphics(const string &vertPath, const string &fragPath);
  bool loadCompute(const string &compPath);

  void bind() const;
  unsigned int id() const { return m_program; }

  void setFloat(const string &name, float value) const;
  void setInt(const string &name, int value) const;

private:
  unsigned int m_program = 0;
};
