#define SURF_DIST .001

mat2 Rot(float a) {
    float s = sin(a), c = cos(a);
    return mat2(c, -s, s, c);
}

float sdBox(vec3 p, vec3 s) {
    p = abs(p) - s;
    return length(max(p, 0.0)) + min(max(p.x, max(p.y, p.z)), 0.0);
}

float sdBox(vec2 p, vec2 s) {
    p = abs(p) - s;
    return length(max(p, 0.0)) + min(max(p.x, p.y), 0.0);
}

float sdLineSeg(vec3 p, vec3 a, vec3 b) {
    vec3 ap = p - a, ab = b - a;
    float t = clamp(dot(ap, ab) / dot(ab, ab), 0.0, 1.0);
    vec3 c = a + ab * t;
    return length(p - c);
}

float sdBall(vec3 p, float a) {
    p.y -= 1.01;
    p.xy *= Rot(a);
    p.y += 1.01;
    float ball = length(p) - .15;
    float ring =
        length(vec2(length(p.xy - vec2(0, .15)) - .03, p.z)) - .01;
    ball = min(ball, ring);
    p.z = abs(p.z);
    float line =
        sdLineSeg(p, vec3(0, .15, 0), vec3(0, 1.01, .4)) - .005;
    return min(ball, line);
}

float GetDist(vec3 p, float time) {
    time += 1.5;
    p = vec3(p.x, p.y + 3.0, p.z) / 3.02;

    float base = sdBox(p, vec3(1, .1, .5)) - .1;
    float bar = length(vec2(sdBox(p.xy, vec2(.8, 1.4)) - .15,
                            abs(p.z) - .4)) -
                .04;

    base += sin(p.x * 10.0) * 0.001;

    float a = sin(time * 3.0);
    float a0 = a * .03, a1 = min(0.0, a), a5 = max(0.0, a);

    float b1 = sdBall(p - vec3(.6, .5, 0), a0 + a1);
    float b2 = sdBall(p - vec3(.3, .5, 0), a0 + (a + a1) * .05);
    float b3 = sdBall(p - vec3(0, .5, 0), a0 + a * .05);
    float b4 = sdBall(p - vec3(-.3, .5, 0), a0 + (a + a5) * .05);
    float b5 = sdBall(p - vec3(-.6, .5, 0), a0 + a5);

    float balls = min(b1, min(b2, min(b3, min(b4, b5))));

    float d = min(base, bar);
    d = min(d, balls);

    return max(d, -p.y);
}
