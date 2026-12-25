#include <metal_stdlib>
using namespace metal;

// Mirrors FrameU in Engine.swift.
struct FrameU {
    float4x4 view, proj, viewProj, invViewProj;
    float4 cam;      // xyz position, w = proj[1][1]
    float4 res;      // w, h, 1/w, 1/h
    float4 clock;    // time, dt, day 0..1, particle count
    float4 sun;      // direction towards the light, w = intensity
    float4 lens;     // focus distance, aperture, point scale, glow gain
    float4 pointer;  // world position, w = strength
    float4 post;     // bloom, vignette, grain, edr headroom
    float4 sky;      // horizon offset, star amount, haze, tint
    float4 p0, p1, p2, p3;
};

struct Impulse { float4 posRadius; float4 color; };

// ---------- noise ----------
inline float hash11(float p) { p = fract(p * .1031); p *= p + 33.33; p *= p + p; return fract(p); }
inline float hash13(float3 p) { p = fract(p * .1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
inline float hash12(float2 p) { float3 q = fract(float3(p.xyx) * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
inline float3 hash33(float3 p) {
    p = fract(p * float3(.1031, .1030, .0973)); p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
}
inline float3 grad3(float3 p) { return normalize(hash33(p) * 2 - 1 + 1e-4); }

inline float gnoise(float3 p) {
    float3 i = floor(p), f = fract(p);
    float3 u = f * f * f * (f * (f * 6 - 15) + 10);
    float n000 = dot(grad3(i), f);
    float n100 = dot(grad3(i + float3(1,0,0)), f - float3(1,0,0));
    float n010 = dot(grad3(i + float3(0,1,0)), f - float3(0,1,0));
    float n110 = dot(grad3(i + float3(1,1,0)), f - float3(1,1,0));
    float n001 = dot(grad3(i + float3(0,0,1)), f - float3(0,0,1));
    float n101 = dot(grad3(i + float3(1,0,1)), f - float3(1,0,1));
    float n011 = dot(grad3(i + float3(0,1,1)), f - float3(0,1,1));
    float n111 = dot(grad3(i + float3(1,1,1)), f - float3(1,1,1));
    return mix(mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
               mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y), u.z);
}
inline float fbm(float3 p, int oct) {
    float a = .5, s = 0;
    for (int i = 0; i < oct; i++) { s += a * gnoise(p); p = p * 2.03 + 17.1; a *= .5; }
    return s;
}
inline float3 curl(float3 p) {
    // analytic-free curl from three offset potentials; cheap enough for a million points
    const float e = .12;
    float3 o1 = float3(31.4, 0, 0), o2 = float3(0, 47.9, 0);
    float py1 = gnoise(p + float3(0, e, 0)),       py0 = gnoise(p - float3(0, e, 0));
    float pz1 = gnoise(p + float3(0, 0, e)),       pz0 = gnoise(p - float3(0, 0, e));
    float qx1 = gnoise(p + o1 + float3(e, 0, 0)),  qx0 = gnoise(p + o1 - float3(e, 0, 0));
    float qz1 = gnoise(p + o1 + float3(0, 0, e)),  qz0 = gnoise(p + o1 - float3(0, 0, e));
    float rx1 = gnoise(p + o2 + float3(e, 0, 0)),  rx0 = gnoise(p + o2 - float3(e, 0, 0));
    float ry1 = gnoise(p + o2 + float3(0, e, 0)),  ry0 = gnoise(p + o2 - float3(0, e, 0));
    return float3((ry1 - ry0) - (qz1 - qz0), (pz1 - pz0) - (rx1 - rx0), (qx1 - qx0) - (py1 - py0)) / (2 * e);
}

// ---------- sky ----------
// One sky that turns continuously from night (0) through dusk (0.5) to day (1).
inline float3 skyColor(float h, float day) {
    // h: 0 at the bottom of the frame, 1 at the top
    const float3 nT = float3(.0012, .0026, .0075), nM = float3(.0030, .0085, .0210), nL = float3(.0085, .0260, .0480);
    const float3 kT = float3(.0110, .0200, .0560), kM = float3(.0720, .0760, .1650), kL = float3(.5200, .2300, .1650);
    const float3 dT = float3(.4300, .5850, .7000), dM = float3(.6900, .7850, .8200), dL = float3(.8650, .8500, .7950);
    float a = smoothstep(0.0, .5, day), b = smoothstep(.5, 1.0, day);
    float3 T = mix(mix(nT, kT, a), dT, b), M = mix(mix(nM, kM, a), dM, b), L = mix(mix(nL, kL, a), dL, b);
    h = saturate(h);
    float band = mix(.45, .30, saturate(1 - abs(day - .38) * 3));      // a thin warm horizon at dusk
    return h < band ? mix(L, M, smoothstep(0.0, band, h)) : mix(M, T, smoothstep(band, 1.0, h));
}

inline float3 rayDir(constant FrameU& U, float2 ndc) {
    float4 a = U.invViewProj * float4(ndc, 0, 1), b = U.invViewProj * float4(ndc, 1, 1);
    return normalize(b.xyz / b.w - a.xyz / a.w);
}

// ---------- lighting for solids ----------
inline float3 shadeSolid(constant FrameU& U, float3 P, float3 N, float3 albedo, float rough, float emissive, float ao) {
    float day = U.clock.z;
    float3 V = normalize(U.cam.xyz - P), L = normalize(U.sun.xyz), H = normalize(L + V);
    float nl = dot(N, L), wrap = saturate((nl + .35) / 1.35);
    float nv = saturate(dot(N, V)), nh = saturate(dot(N, H));
    float3 key = mix(float3(.40, .55, .95) * .55, float3(1.0, .955, .88) * 1.12, day) * U.sun.w;
    float3 skyA = skyColor(.85, day) * mix(5.5, .62, day), gndA = skyColor(.05, day) * mix(1.8, .42, day);
    float3 amb = mix(gndA, skyA, N.y * .5 + .5);
    float a = max(rough * rough, .02), d = nh * nh * (a * a - 1) + 1;
    float spec = min(a * a / (3.1416 * d * d), 24.0) * mix(.02, .09, 1 - rough);
    float fres = pow(1 - nv, 4.0);
    float3 rim = mix(float3(.16, .42, .85) * .55, float3(1) * .20, day) * fres;
    float3 c = albedo * (key * wrap + amb * ao) + key * spec * saturate(nl) + rim * ao;
    return c + albedo * albedo * emissive * mix(2.6, .30, day);
}
