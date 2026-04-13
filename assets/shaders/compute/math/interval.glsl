struct Interval {
    float lo;
    float hi;
};

Interval IScalar(float x) { return Interval(x, x); }

Interval IAdd(Interval a, Interval b) {
    return Interval(a.lo + b.lo, a.hi + b.hi);
}

Interval ISub(Interval a, Interval b) {
    return Interval(a.lo - b.hi, a.hi - b.lo);
}

Interval IMul(Interval a, Interval b) {
    float p0 = a.lo * b.lo;
    float p1 = a.lo * b.hi;
    float p2 = a.hi * b.lo;
    float p3 = a.hi * b.hi;
    return Interval(min(min(p0, p1), min(p2, p3)),
                    max(max(p0, p1), max(p2, p3)));
}

Interval IMul(Interval a, float s) { return IMul(a, IScalar(s)); }

float IDiameter(Interval a) { return a.hi - a.lo; }

float IMid(Interval a) { return 0.5 * (a.lo + a.hi); }

// Tight hull for sin on [lo,hi] (checks interior extrema at ±π/2 + 2πk).
Interval ISin(Interval t) {
    float lo = t.lo;
    float hi = t.hi;
    if (lo > hi) {
        float tmp = lo;
        lo = hi;
        hi = tmp;
    }
    float sLo = sin(lo);
    float sHi = sin(hi);
    float outLo = min(sLo, sHi);
    float outHi = max(sLo, sHi);
    const float PIO2 = 1.57079633;
    const float TWOPI = 6.28318531;
    int k0 = int(floor((lo - PIO2) / TWOPI));
    int k1 = int(ceil((hi - PIO2) / TWOPI));
    for (int k = k0; k <= k1; ++k) {
        float x = PIO2 + float(k) * TWOPI;
        if (x >= lo && x <= hi) {
            outHi = max(outHi, 1.0);
        }
    }
    k0 = int(floor((lo + PIO2) / TWOPI));
    k1 = int(ceil((hi + PIO2) / TWOPI));
    for (int k = k0; k <= k1; ++k) {
        float x = -PIO2 + float(k) * TWOPI;
        if (x >= lo && x <= hi) {
            outLo = min(outLo, -1.0);
        }
    }
    return Interval(outLo, outHi);
}
