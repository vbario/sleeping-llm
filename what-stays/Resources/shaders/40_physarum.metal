// ---------- Physarum: a slime mould made of agents that only smell what is in front of them ----------
struct Agent { float2 p; float a; float s; };
struct PhysU { float4 sense; float4 food[12]; float4 misc; };  // sense: angle, distance, turn, speed; food xy, strength, radius; misc: decay, n food, seed, deposit

kernel void physInit(device Agent* A [[buffer(0)]], constant PhysU& C [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    float r = sqrt(hash11(i * .731 + C.misc.z)) * .045, th = hash11(i * 1.37 + 3) * 6.2832;
    A[i].p = float2(.5) + r * float2(cos(th), sin(th)); A[i].a = th; A[i].s = hash11(i * 2.11);
}
kernel void physStep(device Agent* A [[buffer(0)]], constant PhysU& C [[buffer(1)]],
                     texture2d<float, access::sample> T [[texture(0)]], device atomic_uint* D [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    Agent g = A[i];
    float sa = C.sense.x, sd = C.sense.y;
#define probe(ang) T.sample(s, g.p + sd * float2(cos(ang), sin(ang))).r
    float f = probe(g.a), l = probe(g.a + sa), r = probe(g.a - sa);
    float rnd = hash12(g.p * 4096 + g.s + C.misc.z);
#undef probe
    if (f < l && f < r) g.a += (rnd > .5 ? 1 : -1) * C.sense.z;
    else if (l > r) g.a += C.sense.z * (.6 + .4 * rnd);
    else if (r > l) g.a -= C.sense.z * (.6 + .4 * rnd);
    float2 np = g.p + C.sense.w * float2(cos(g.a), sin(g.a)) * (.7 + .6 * g.s);
    if (length(np - .5) > .485) { g.a = atan2(.5 - g.p.y, .5 - g.p.x) + (rnd - .5) * 1.5; np = g.p; }
    g.p = np;
    A[i] = g;
    uint W = T.get_width();
    uint2 q = uint2(clamp(g.p, 0.0, .9999) * W);
    atomic_fetch_add_explicit(&D[q.y * W + q.x], 1, memory_order_relaxed);
}
kernel void physDiffuse(texture2d<float, access::read> In [[texture(0)]], texture2d<float, access::write> Out [[texture(1)]],
                        device atomic_uint* D [[buffer(2)]], constant PhysU& C [[buffer(1)]], uint2 q [[thread_position_in_grid]]) {
    int W = In.get_width(); float sum = 0;
    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++)
        sum += In.read(uint2(clamp(int2(q) + int2(x, y), 0, W - 1))).r;
    float dep = float(atomic_exchange_explicit(&D[q.y * W + q.x], 0, memory_order_relaxed));
    float v = mix(In.read(q).r, sum / 9, .55) * C.misc.x + min(dep, 6.0) * C.misc.w;
    float2 uv = (float2(q) + .5) / W;
    for (int k = 0; k < int(C.misc.y); k++) {
        float d = length(uv - C.food[k].xy);
        v += C.food[k].z * exp(-d * d / (C.food[k].w * C.food[k].w)) * .12;
    }
    Out.write(float4(min(v, 9.0), 0, 0, 1), q);
}

inline float trailH(texture2d<float> T, sampler s, float2 u) { float v = T.sample(s, u).r; return v / (v + 1.6); }

struct DishV { float4 pos [[position]]; float3 P; float2 uv; };
vertex DishV dishVertex(uint v [[vertex_id]], constant FrameU& U [[buffer(0)]], constant float4& place [[buffer(1)]]) {
    float2 q = float2(v & 1, v >> 1);
    DishV o; o.uv = q; float2 w = (q * 2 - 1) * place.w;
    o.P = place.xyz + float3(w.x, 0, w.y);
    o.pos = U.viewProj * float4(o.P, 1); return o;
}
fragment SolidOut dishFragment(DishV in [[stage_in]], constant FrameU& U [[buffer(0)]], constant PhysU& C [[buffer(2)]],
                               constant float4& fade [[buffer(3)]], texture2d<float> T [[texture(0)]]) {
    constexpr sampler s(filter::linear, mip_filter::none, address::clamp_to_edge);
    float2 c = in.uv - .5; float r = length(c);
    if (r > .5) discard_fragment();
    if (fade.x < .999 && gnoise(in.P * 14) * .5 + .5 > fade.x * 1.2 - .1) discard_fragment();
    float e = 1.5 / T.get_width();
    float h = trailH(T, s, in.uv);
    float hx = trailH(T, s, in.uv + float2(e, 0)) - trailH(T, s, in.uv - float2(e, 0)), hy = trailH(T, s, in.uv + float2(0, e)) - trailH(T, s, in.uv - float2(0, e));
    float3 N = normalize(float3(-hx * 2.6, .55, -hy * 2.6));
    float day = U.clock.z;
    float3 agar = mix(float3(.020, .035, .045), float3(.55, .59, .56), day);
    float3 body = mix(float3(.95, .60, .06), float3(.80, .47, .03), day), deep = mix(float3(.80, .28, .02), float3(.62, .33, .02), day);
    float m = smoothstep(.10, .42, h);
    float3 alb = mix(agar, mix(body, deep, smoothstep(.55, .95, h)), m);
    float em = m * mix(.55, .05, day);
    for (int k = 0; k < int(C.misc.y); k++) {
        float d = length(in.uv - C.food[k].xy);
        float disc = smoothstep(.019, .016, d) * step(.01, C.food[k].z);
        alb = mix(alb, float3(.78, .70, .56) * mix(.6, 1.0, day), disc * (1 - m * .6)); N = normalize(mix(N, float3(0, 1, 0), disc * .5));
    }
    float rim = smoothstep(.492, .497, r);
    alb = mix(alb, float3(.75, .86, .90) * mix(.2, 1.0, day), rim);
    SolidOut o; o.color = float4(shadeSolid(U, in.P, N, alb, mix(.75, .22, m), em, 1), 1); return o;
}
