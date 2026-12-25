// ---------- sky, ambient occlusion, composite, bloom, grade ----------
fragment float4 skyFragment(FullV in [[stage_in]], constant FrameU& U [[buffer(0)]]) {
    float day = U.clock.z;
    float2 uv = in.ndc * .5 + .5;
    float3 rd = rayDir(U, in.ndc);
    float h = saturate(uv.y * .55 + (rd.y * .5 + .5) * .45 + U.sky.x);
    float3 c = skyColor(h, day);
    // slow haze, so that the background is a place and not a gradient
    float f = fbm(rd * 2.1 + float3(U.clock.x * .008, 0, U.clock.x * .005), 4);
    c *= 1 + f * mix(.85, .10, day) * U.sky.z;
    float s = U.sky.y * (1 - smoothstep(.15, .5, day));
    if (s > .001) {
        float3 g = rd * 190; float3 i = floor(g); float3 k = hash33(i);
        float d = length(fract(g) - .5 - (k - .5) * .6);
        float tw = .7 + .3 * sin(U.clock.x * (1 + 3 * k.x) + k.y * 40);
        c += s * step(.982, k.z) * exp(-d * d * 110) * tw * mix(float3(.55, .75, 1.0), float3(1, .88, .70), k.x) * .55;
    }
    return float4(c, 0);
}

inline float3 unproj(constant FrameU& U, float2 u, float d) { float4 p = U.invViewProj * float4(u.x * 2 - 1, 1 - u.y * 2, d, 1); return p.xyz / p.w; }

kernel void ssao(depth2d<float> Z [[texture(0)]], texture2d<float, access::write> O [[texture(1)]],
                 constant FrameU& U [[buffer(0)]], uint2 q [[thread_position_in_grid]]) {
    constexpr sampler s(filter::nearest, address::clamp_to_edge);
    float2 res = float2(O.get_width(), O.get_height());
    float2 uv = (float2(q) + .5) / res;
    float z = Z.sample(s, uv);
    if (z >= 1) { O.write(float4(1), q); return; }
#define W(u, d) unproj(U, u, d)
    float3 P = W(uv, z);
    float2 e = 1 / res;
    float3 dx1 = W(uv + float2(e.x, 0), Z.sample(s, uv + float2(e.x, 0))) - P, dx0 = P - W(uv - float2(e.x, 0), Z.sample(s, uv - float2(e.x, 0)));
    float3 dy1 = W(uv + float2(0, e.y), Z.sample(s, uv + float2(0, e.y))) - P, dy0 = P - W(uv - float2(0, e.y), Z.sample(s, uv - float2(0, e.y)));
    float3 dx = length_squared(dx1) < length_squared(dx0) ? dx1 : dx0, dy = length_squared(dy1) < length_squared(dy0) ? dy1 : dy0;
    float3 N = normalize(cross(dy, dx));
    if (dot(N, U.cam.xyz - P) < 0) N = -N;
    float dist = length(U.cam.xyz - P);
    float R = .16, px = R * U.cam.w * .5 / dist;
    float a = hash12(float2(q)) * 6.2832, occ = 0;
    const int n = 14;
    for (int i = 0; i < n; i++) {
        float r = (i + .5) / n; float th = a + i * 2.39996;
        float2 u = uv + float2(cos(th) * res.y / res.x, sin(th)) * px * sqrt(r);
        float3 d = W(u, Z.sample(s, u)) - P;
        float l = length(d) + 1e-5;
        occ += saturate(dot(N, d) / l - .08) * smoothstep(R * 1.8, 0, l);
    }
    O.write(float4(saturate(1 - 2.1 * occ / n)), q);
}
kernel void aoBlur(texture2d<float, access::sample> I [[texture(0)]], texture2d<float, access::write> O [[texture(1)]],
                   uint2 q [[thread_position_in_grid]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float2 e = 1 / float2(O.get_width(), O.get_height()), uv = (float2(q) + .5) * e; float v = 0;
    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) v += I.sample(s, uv + float2(x, y) * e * 1.5).r;
    O.write(float4(v / 9), q);
}

fragment float4 compositeFragment(FullV in [[stage_in]], constant FrameU& U [[buffer(0)]],
                                  texture2d<float> Opaque [[texture(0)]], texture2d<float> Glow [[texture(1)]],
                                  texture2d<float> AO [[texture(2)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float2 uv = float2(in.ndc.x, -in.ndc.y) * .5 + .5;
    float day = smoothstep(.35, .85, U.clock.z);
    float4 o = Opaque.sample(s, uv);
    float3 c = o.rgb * mix(1.0, AO.sample(s, uv).r, saturate(o.a));
    float4 g = Glow.sample(s, uv);
    // by night the points emit; by day the same points absorb, like ink
    float3 night = c + g.rgb;
    float3 inked = c * exp(-1.9 * max(g.aaa - g.rgb, 0.0));
    inked = mix(inked, g.rgb / max(g.a, 1e-4) * .92, saturate(1 - exp(-.42 * g.a)) * .55);
    return float4(mix(night, inked, day), 1);
}

fragment float4 bloomDown(FullV in [[stage_in]], texture2d<float> T [[texture(0)]], constant float& first [[buffer(0)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float2 uv = float2(in.ndc.x, -in.ndc.y) * .5 + .5, e = 1 / float2(T.get_width(), T.get_height());
    float3 a = T.sample(s, uv).rgb * 4;
    a += T.sample(s, uv + e * float2(-1, -1)).rgb + T.sample(s, uv + e * float2(1, -1)).rgb
       + T.sample(s, uv + e * float2(-1, 1)).rgb + T.sample(s, uv + e * float2(1, 1)).rgb;
    a /= 8;
    if (first > .5) { float l = max(a.r, max(a.g, a.b)); a *= min(1.0, 14.0 / max(l, 1e-3)); }
    return float4(a, 1);
}
fragment float4 bloomUp(FullV in [[stage_in]], texture2d<float> T [[texture(0)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float2 uv = float2(in.ndc.x, -in.ndc.y) * .5 + .5, e = 1 / float2(T.get_width(), T.get_height());
    float3 a = T.sample(s, uv).rgb * 4;
    a += 2 * (T.sample(s, uv + e * float2(1, 0)).rgb + T.sample(s, uv - e * float2(1, 0)).rgb
            + T.sample(s, uv + e * float2(0, 1)).rgb + T.sample(s, uv - e * float2(0, 1)).rgb);
    a += T.sample(s, uv + e).rgb + T.sample(s, uv - e).rgb + T.sample(s, uv + e * float2(1, -1)).rgb + T.sample(s, uv + e * float2(-1, 1)).rgb;
    return float4(a / 16, 1);
}

inline float3 toneCurve(float3 x) {
    // Filmic shoulder on the brightest channel, so that amber stays amber as it saturates,
    // with a little of the per-channel curve mixed in for hot cores.
    x = max(x, 0.0);
    float m = max(x.r, max(x.g, x.b)) + 1e-5;
    float y = (m * (2.43 * m + .03)) / (m * (2.35 * m + .59) + .12);
    float3 hue = x / m * y;
    float3 per = (x * (2.43 * x + .03)) / (x * (2.35 * x + .59) + .12);
    return saturate(mix(hue, per, .16));
}
inline float lumaAt(texture2d<float> T, sampler s, float2 u) { float3 c = T.sample(s, u).rgb; c = c / (1 + c); return dot(c, float3(.3, .59, .11)); }

fragment float4 gradeFragment(FullV in [[stage_in]], constant FrameU& U [[buffer(0)]], texture2d<float> T [[texture(0)]],
                              texture2d<float> B [[texture(1)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float2 uv = float2(in.ndc.x, -in.ndc.y) * .5 + .5, e = U.res.zw;
    // small FXAA on luma: solids are multisampled, ray-marched edges are not
#define L(u) lumaAt(T, s, u)
    float nw = L(uv - e), ne = L(uv + float2(e.x, -e.y)), sw = L(uv + float2(-e.x, e.y)), se = L(uv + e), m = L(uv);
    float lo = min(m, min(min(nw, ne), min(sw, se))), hi = max(m, max(max(nw, ne), max(sw, se)));
    float2 dir = float2(-((nw + ne) - (sw + se)), (nw + sw) - (ne + se));
    float red = max((nw + ne + sw + se) * .03125, .0078);
    dir = clamp(dir / (min(abs(dir.x), abs(dir.y)) + red), -6.0, 6.0) * e;
    float3 c = T.sample(s, uv).rgb;
    if (hi - lo > .06) {
        float3 a = .5 * (T.sample(s, uv + dir * (1. / 3 - .5)).rgb + T.sample(s, uv + dir * (2. / 3 - .5)).rgb);
        float3 b = a * .5 + .25 * (T.sample(s, uv - dir * .5).rgb + T.sample(s, uv + dir * .5).rgb);
        float lb = dot(b / (1 + b), float3(.3, .59, .11)); c = (lb < lo || lb > hi) ? a : b;
    }
    float day = U.clock.z;
    c = mix(c, B.sample(s, uv).rgb, U.post.x * mix(1.0, .30, smoothstep(.3, .8, day)));
    float2 q = in.ndc * float2(.86, 1.0);
    float vig = 1 - U.post.y * mix(1.0, .28, day) * smoothstep(.35, 1.75, dot(q, q));
    c *= vig;
    float mx = max(c.r, max(c.g, c.b)) + 1e-5, soft = mx < .78 ? mx : .78 + .22 * (1 - exp(-(mx - .78) / .22));
    float3 t = mix(toneCurve(c * 1.12), c * soft / mx, smoothstep(.45, .95, day));
    if (U.post.w > 1.01) t += max(c - 1.2, 0.0) * .12 * (U.post.w - 1) * (1 - day);
    // grain in display space, which also hides banding in the night gradients
    float n = hash12(in.pos.xy + fract(U.clock.x) * 517) + hash12(in.pos.yx + 91 + fract(U.clock.x) * 311) - 1;
    float3 d = select(1.055 * pow(max(t, 1e-6), 1 / 2.4) - .055, 12.92 * t, t < .0031308);
    d = max(d + n * U.post.z * mix(.016, .010, day), 0.0);
    t = select(pow((d + .055) / 1.055, 2.4), d / 12.92, d < .04045);
    return float4(t, 1);
}
