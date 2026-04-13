// Port of the Sponza-style distance function into the repo scene format.
// This file is shader-ready but is not yet wired into the build path, which
// still includes scene/cradle.glsl from the host and compute shaders.

#define SURF_DIST .001

const float kPi = 3.14159265;

float vmax(vec3 v) {
    return max(max(v.x, v.y), v.z);
}

float vmax(vec2 v) {
    return max(v.x, v.y);
}

float fBox(vec3 p, vec3 b) {
    vec3 d = abs(p) - b;
    return length(max(d, vec3(0.0))) + vmax(min(d, vec3(0.0)));
}

float fCylinder(vec3 p) {
    float d = length(p.xz) - 0.5;
    d = max(d, abs(p.y) - 1.0);
    return d;
}

float fCylinder(vec3 p, float r, float height) {
    float d = length(p.xz) - r;
    d = max(d, abs(p.y) - height);
    return d;
}

float domainRepeat1D(float p, float size) {
    return mod(p + size * 0.5, size) - size * 0.5;
}

vec2 pModPolar(vec2 p, float repetitions) {
    float angle = 2.0 * kPi / repetitions;
    float a = atan(p.y, p.x) + angle / 2.0;
    float r = length(p);
    a = mod(a, angle) - angle / 2.0;
    return vec2(cos(a), sin(a)) * r;
}

vec3 rdX(vec3 p) {
    return vec3(p.x, p.z, -p.y);
}

vec3 rdY(vec3 p) {
    return vec3(-p.z, p.y, p.x);
}

vec3 rdZ(vec3 p) {
    return vec3(-p.y, p.x, p.z);
}

float smin(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0);
    return min(a, b) - h * h * 0.25 / k;
}

vec2 rotate(vec2 a, float theta) {
    return vec2(a.x * cos(theta) - a.y * sin(theta),
                a.x * sin(theta) + a.y * cos(theta));
}

float GetDist(vec3 pIn, float time) {
    time *= 0.9;

    float x = pIn.x;
    float y = pIn.y + 3.0;
    float z = pIn.z;

    float xo = x;
    float yo = y;
    float zo = z;

    float theta = kPi / 4.0;

    y = domainRepeat1D(y, 3.0);
    y += 0.9;

    vec3 p = vec3(x, y, z);
    p.xz = rotate(p.xz, -theta);
    p.z = abs(p.z);
    p.xz = rotate(p.xz, theta);
    p.xz += vec2(2.5, 2.5);
    p.z += 1.11;

    vec3 wsPos = vec3(0.0);
    vec4 a0 = vec4(p, 1.0);
    vec4 a1 = a0 - vec4(0.0, 0.0, -0.383, 0.0);
    vec4 a2 = (a1 * vec4(0.5, 0.5, 0.455, 1.0)) - vec4(0.0, -0.292, 0.0, 0.0);
    vec4 a3 = a2 - vec4(0.0, -0.92, 7.248, 0.0);
    vec4 a4 = a3;
    vec4 a5 = a4 - vec4(-0.01, 0.0, 0.0, 0.0);
    a5.z = domainRepeat1D(a5.z, 1.01);
    wsPos = (mat4(0.0, -1.0, 0.0, 0.0,
                  1.0, 0.0, 0.0, 0.0,
                  0.0, 0.0, 1.0, 0.0,
                  -1.484, -0.327, 0.0, 1.0) * a5).xyz;
    float d5 = fCylinder(wsPos, 0.45, 0.836);

    wsPos = (mat4(0.0, 0.0, 1.0, 0.0,
                  1.0, 0.0, 0.0, 0.0,
                  0.0, 1.0, 0.0, 0.0,
                  -1.47, 0.0, 0.554, 1.0) * a4).xyz;
    float d4 = min(d5, fCylinder(wsPos, 0.5, 20.0));

    wsPos = a3.xyz - vec3(-0.752, 1.912, -7.33);
    float d3 = max(-d4, fBox(wsPos, vec3(0.813, 0.475, 12.104)));

    vec4 a6 = (a2 * vec4(1.0, 1.0, 0.99, 1.0)) - vec4(0.0, -0.339, 0.681, 0.0);
    a6.z = domainRepeat1D(a6.z, 1.0);
    wsPos = a6.xyz - vec3(0.0, 0.566, 0.0);
    float d6 = fCylinder(wsPos, 0.08, 0.303);
    wsPos = a6.xyz - vec3(0.0, 0.863, 0.0);
    d6 = min(d6, fBox(wsPos, vec3(0.103, 0.038, 0.103)));
    wsPos = a6.xyz - vec3(-1.107, 0.863, 0.0);
    d6 = min(d6, fBox(wsPos, vec3(0.103, 0.038, 0.103)));
    wsPos = a6.xyz - vec3(0.0, 1.922, 0.0);
    d6 = min(d6, fCylinder(wsPos, 0.08, 0.128));

    float d2 = min(d3, d6);

    vec4 a7 = mat4(0.0, -1.091, 0.0, 0.0,
                   1.091, 0.0, 0.0, 0.0,
                   0.0, 0.0, 1.091, 0.0,
                   -0.655, 0.0, -7.908, 1.0) * a2;
    float d7 = dot(a7.xyz - vec3(-0.064, 9.47, -25.162), vec3(1.0, 0.0, 0.0));

    vec4 a8 = a7;
    a8.z = domainRepeat1D(a8.z, 1.102);
    wsPos = a8.xyz;
    float d8 = fCylinder(wsPos, 0.584, 9.167);
    wsPos = a8.xyz - vec3(0.0, -0.077, 0.0);
    d8 = max(-d8, fCylinder(wsPos, 0.625, 0.049));
    d7 = max(-d7, d8);
    d2 = min(d2, d7);

    wsPos = a2.xyz - vec3(-1.704, 1.46, 0.0);
    d2 = min(d2, fBox(wsPos, vec3(1.93, 0.037, 27.801)));

    vec4 a9 = a2 - vec4(0.0, 0.0, -0.327, 0.0);
    a9.z = domainRepeat1D(a9.z, 1.01);
    wsPos = (mat4(0.374, 0.927, 0.0, 0.0,
                  -0.927, 0.374, 0.0, 0.0,
                  0.0, 0.0, 1.0, 0.0,
                  1.137, -0.759, 0.0, 1.0) * a9).xyz;
    float d9 = fCylinder(wsPos, 0.01, 0.228);
    wsPos = (a9.xyz * vec3(11.434)) - vec3(0.054, 1.248, 0.0);
    d9 = min(d9, length(wsPos - vec3(0.0, 13.0, 0.0)) - 0.7);
    d2 = min(d2, d9);

    float d0 = d2;
    d0 = min(d0, yo + 1.42);
    d0 = min(d0, p.x + 2.2);
    d0 = max(d0, yo - 4.5);

    float timescale = 0.3;
    vec3 mover = vec3(-4.0 * cos(time * timescale),
                      -2.5 * cos(time * timescale),
                      4.0 * cos(time * timescale));
    d0 = smin(d0, length(vec3(xo, yo, zo) - mover - vec3(0.4, 0.0, 0.4)) - 0.9, 1.3);

    d0 = max(d0, p.x + p.z - 12.0);
    d0 = max(d0, xo - 4.96);
    d0 = max(d0, zo - 4.96);

    return d0;
}
