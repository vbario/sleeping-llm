// ---------- the synapse, ray-marched and cut open ----------
// p0: spine growth 0..1, bouton activity 0..1, magnesium lifted 0..1, tag glow 0..1
// p1: psd strength, calcium 0..1, presence, cut depth
inline float smin(float a, float b, float k) { float h = max(k - abs(a - b), 0.0) / k; return min(a, b) - h * h * k * .25; }
inline float sdCaps(float3 p, float3 a, float3 b, float r) {
    float3 pa = p - a, ba = b - a; float h = saturate(dot(pa, ba) / dot(ba, ba)); return length(pa - ba * h) - r;
}
inline float sdEll(float3 p, float3 r) { float k0 = length(p / r), k1 = length(p / (r * r)); return k0 * (k0 - 1) / k1; }

// The surface texture is only a hundredth deep, so it is worked out only for points near the surface.
inline float rough3(float d, float3 q) { return d > .05 ? d - .012 : d - .012 * gnoise(q); }
inline float sdPre0(float3 p) {
    float3 q = p - float3(0, .74, 0);
    float d = sdEll(q, float3(.62, .43, .56));
    // flatten the face that looks at the cleft
    d = max(d, -(p.y - .385) - .02 * cos(p.x * 5));
    float ax = sdCaps(p, float3(-.12, 1.0, 0), float3(-.75, 1.95, -.25), .155);
    float ax2 = sdCaps(p, float3(-.75, 1.95, -.25), float3(-2.6, 2.35, -.9), .150);
    return smin(d, min(ax, ax2), .30);
}
inline float sdPre(float3 p) { return rough3(sdPre0(p), p * 5.0); }
inline float sdPost(float3 p, float g) {
    float3 c = float3(0, -.06 - .03 * g, 0);
    float R = mix(.30, .47, g);
    float d = sdEll(p - c, float3(R * 1.12, R * .82, R * 1.05));
    d = max(d, p.y - (.235 + .02 * cos(p.x * 5)));
    float neck = sdCaps(p, float3(0, -.2, 0), float3(.05, -.98, 0), mix(.075, .125, g));
    d = smin(d, neck, .16);
    float den = sdCaps(p, float3(-3.2, -1.36, .25), float3(3.2, -1.18, -.3), .34);
    d = smin(d, den, .22);
    return rough3(d, p * 5.0 + 9);
}
struct Hit { float d; float id; };
inline float2 synMap(float3 p, constant FrameU& U) {
    float a = sdPre(p), b = sdPost(p, U.p0.x);
    return a < b ? float2(a, 1) : float2(b, 2);
}
struct RayOut { float4 color [[color(0)]]; float depth [[depth(any)]]; };
struct FullV { float4 pos [[position]]; float2 ndc; };

vertex FullV fullVertex(uint v [[vertex_id]]) {
    float2 p = float2((v << 1) & 2, v & 2) * 2 - 1;
    FullV o; o.pos = float4(p, 0, 1); o.ndc = p; return o;
}

inline float vesicle(float3 p, constant FrameU& U, thread float3& cc) {
    // vesicles sit on a jittered lattice inside the bouton
    float3 q = p - float3(0, .74, 0);
    const float s = .152;
    float3 id = floor(q / s);
    float best = 1e3;
    if (sdPre0(p) > .12) return .10;
    for (int k = 0; k < 8; k++) {
        float3 i = id + float3(k & 1, (k >> 1) & 1, k >> 2) - .5;
        i = floor(i + .5);
        float3 h = hash33(i + 40);
        if (h.y <= .18) continue;
        float3 c = (i + .5 + (h - .5) * .55) * s;
        c.y -= U.p0.y * .05 * h.x;
        c += .006 * sin(U.clock.x * (1 + h) * 2 + h * 6);
        float d = length(q - c) - .043;
        if (d < best && sdPre0(c + float3(0, .74, 0)) < -.075) { best = d; cc = c; }
    }
    return best;
}

fragment RayOut synapseFragment(FullV in [[stage_in]], constant FrameU& U [[buffer(0)]]) {
    float3 ro = U.cam.xyz, rd = rayDir(U, in.ndc);
    float cut = U.p1.w, day = U.clock.z;
    // bounding slab test keeps empty pixels cheap
    float t = max(0.0, length(ro) - 3.6), tEnd = length(ro) + 4.2;
    float3 P = ro; float id = 0; bool hit = false, onCut = false, isVes = false;
    float3 vc = 0;
    float tc = (cut - ro.z) / rd.z;                      // the cut plane, looking from +z
    bool front = ro.z > cut;
    if (front && tc > 0) {
        float3 C = ro + rd * tc;
        if (max(abs(C.x) / 3.2, abs(C.y) / 2.4) < 1) {
            float2 m = synMap(C, U);
            if (m.x < 0) { hit = true; onCut = true; P = C; id = m.y; t = tc; }
            else t = max(t, tc);
        } else t = max(t, tc);
    }
    if (!hit) {
        for (int i = 0; i < 84 && t < tEnd; i++) {
            P = ro + rd * t;
            float2 m = synMap(P, U);
            if (m.x < .0012 * t) { hit = true; id = m.y; break; }
            t += m.x * (m.x > .10 ? .95 : .84);
        }
    } else if (id == 1) {
        // vesicles bulge out of the cut face towards us
        float tv = tc - .06; float3 cc;
        for (int i = 0; i < 18; i++) {
            float3 q = ro + rd * tv; float d = vesicle(q, U, cc);
            if (d < .0015) { isVes = true; P = q; vc = cc; t = tv; break; }
            tv += d * .8; if (tv > tc + .05) break;
        }
    }
    if (!hit) discard_fragment();
    float3 N;
    float3 alb; float em = 0, rough = .55, ao = 1;
    float3 pre = mix(float3(.95, .50, .10), float3(.90, .56, .25), day);
    float3 post = mix(float3(.10, .34, .80), float3(.30, .52, .76), day);
    float3 base = id == 1 ? pre : post;
    if (isVes) {
        N = normalize((P - float3(0, .74, 0)) - vc);
        alb = mix(float3(1.0, .72, .28), float3(.93, .66, .30), day); rough = .35; em = .10 + .25 * U.p0.y;
    } else if (onCut) {
        N = float3(0, 0, 1);
        float d = -(id == 1 ? sdPre(P) : sdPost(P, U.p0.x));
        float mem = smoothstep(.040, .028, d);
        float grain = fbm(P * 14 + float3(0, 0, U.clock.x * .05), 3);
        float3 cyto = mix(base * mix(.10, .80, day), base * mix(.26, 1.0, day), .5 + grain);
        cyto = mix(cyto, float3(1) * mix(.05, .86, day), day * .35);
        alb = mix(cyto, base * mix(.95, .70, day), mem);
        // active zone and postsynaptic density
        float az = smoothstep(.10, .02, d) * smoothstep(.34, .22, abs(P.x)) * (id == 1 ? smoothstep(.50, .40, P.y) : smoothstep(.10, .19, P.y));
        alb = mix(alb, id == 1 ? float3(.85, .25, .05) : mix(float3(.45, .75, 1.0), float3(.05, .22, .50), day), az * (id == 1 ? .55 : .35 + .65 * U.p1.x));
        em = (id == 2 ? az * U.p1.x * .5 : 0) + mem * .10;
        if (id == 2) {   // calcium floods the head, a tag glows on the density
            float head = smoothstep(.55, .0, length(P - float3(0, .02, 0)));
            alb = mix(alb, mix(float3(.55, .95, 1.0), float3(.10, .50, .72), day), head * U.p1.y * .75);
            em += head * U.p1.y * .55;
            alb = mix(alb, float3(1.0, .80, .30), az * U.p0.w * .85); em += az * U.p0.w * 1.2;
        }
        rough = .8;
        ao = mix(.75, 1.0, smoothstep(0.0, .14, d));
    } else {
        const float2 e = float2(.0015, 0);
        N = normalize(float3(synMap(P + e.xyy, U).x - synMap(P - e.xyy, U).x,
                             synMap(P + e.yxy, U).x - synMap(P - e.yxy, U).x,
                             synMap(P + e.yyx, U).x - synMap(P - e.yyx, U).x));
        float o = 0, sca = 1;
        for (int i = 1; i <= 5; i++) { float h = .035 * i; o += (h - synMap(P + N * h, U).x) * sca; sca *= .75; }
        ao = saturate(1 - 2.4 * o);
        N = normalize(N + .10 * float3(gnoise(P * 22), gnoise(P * 22 + 5), gnoise(P * 22 + 9)));
        alb = base * (.80 + .25 * gnoise(P * 9)); rough = .42;
        float3 V = normalize(U.cam.xyz - P);
        em = pow(1 - saturate(dot(N, V)), 2.5) * mix(.35, .06, day);
    }
    float3 col = shadeSolid(U, P, N, alb, rough, em, ao);
    float4 clip = U.viewProj * float4(P, 1);
    float haze = smoothstep(4.0, 8.0, t);
    col = mix(col, skyColor(in.ndc.y * .5 + .5, day), haze);
    if (U.p1.z < .999 && hash12(in.pos.xy) > U.p1.z) discard_fragment();
    RayOut o; o.color = float4(col, 1); o.depth = clip.z / clip.w; return o;
}
