#pragma once

#include <algorithm>
#include <cmath>

#include "buffer.h"

// CPU reference helpers for interval operations.
// Useful for unit tests against GLSL interval code.

namespace interval_math {

inline Interval make(float lo, float hi) { return Interval{lo, hi}; }
inline Interval from_scalar(float x) { return Interval{x, x}; }
inline float diameter(const Interval &i) { return i.hi - i.lo; }
inline float mid(const Interval &i) { return 0.5f * (i.lo + i.hi); }

inline Interval add(const Interval &a, const Interval &b) {
  return make(a.lo + b.lo, a.hi + b.hi);
}

inline Interval sub(const Interval &a, const Interval &b) {
  return make(a.lo - b.hi, a.hi - b.lo);
}

inline Interval mul(const Interval &a, const Interval &b) {
  const float p0 = a.lo * b.lo;
  const float p1 = a.lo * b.hi;
  const float p2 = a.hi * b.lo;
  const float p3 = a.hi * b.hi;
  return make(std::min(std::min(p0, p1), std::min(p2, p3)),
              std::max(std::max(p0, p1), std::max(p2, p3)));
}

inline Interval cap(const Interval &a, const Interval &domain) {
  return make(std::max(a.lo, domain.lo), std::min(a.hi, domain.hi));
}

inline bool contains(const Interval &a, float x) { return a.lo <= x && x <= a.hi; }

} // namespace interval_math
