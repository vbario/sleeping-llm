// ---------- the million points ----------
struct Target { packed_float3 pos; float size; half4 nrmPhase; ushort group; half shade; half u; half v; };
struct Particle { float4 pos; float4 vel; float4 col; };      // pos.w seed, col = smoothed group colour + gain
// Per-group look, written by the scene every frame.
//   color   rgb + gain          motion  noise amplitude, pulse speed, pulse gain, spring
//   form    facing cull 0..1, surface light 0..1, offset along normal, size multiplier
//   shift   world offset xyz, spin about y
struct Group { float4 color; float4 motion; float4 form; float4 shift; };

kernel void particleReset(device Particle* P [[buffer(0)]], const device Target* T [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    float3 h = hash33(float3(i & 1023, (i >> 10) & 1023, 7)) * 2 - 1;
    P[i].pos = float4(float3(T[i].pos) + h * .02, hash11(float(i % 65521) + .37));
    P[i].vel = float4(0); P[i].col = float4(0);
}

kernel void particleStep(device Particle* P [[buffer(0)]], const device Target* T [[buffer(1)]],
                         constant FrameU& U [[buffer(2)]], const device Group* G [[buffer(3)]],
                         constant float4& flow [[buffer(4)]],     // turbulence, morph energy, settle, _
                         uint i [[thread_position_in_grid]]) {
    Particle p = P[i];
    Target t = T[i];
    Group g = G[t.group];
    float dt = min(U.clock.y, .033);
    float3 goal = float3(t.pos);
    float s = sin(g.shift.w), c = cos(g.shift.w);
    goal = float3(goal.x * c + goal.z * s, goal.y, -goal.x * s + goal.z * c) + g.shift.xyz;
    goal += float3(t.nrmPhase.xyz) * g.form.z;
    float seed = p.pos.w;
    float3 to = goal - p.pos.xyz;
    float dist = length(to);
    // springs differ a little per point, so shapes arrive like a flock and not like a sheet
    float k = mix(5.0, 24.0, seed * seed) * g.motion.w * flow.z;
    float3 a = to * k;
    float turb = flow.x * smoothstep(.02, 1.2, dist) + g.motion.x;
    if (turb > .001) a += curl(p.pos.xyz * 1.15 + float3(0, U.clock.x * .11, seed * .7)) * turb * 9.0;
    if (U.pointer.w > 0) {
        float3 d = p.pos.xyz - U.pointer.xyz;
        float q = dot(d, d);
        a += normalize(d + 1e-4) * U.pointer.w * exp(-q * 26.0) * 5.0;
    }
    float damp = 2 * sqrt(max(k, .01)) * .82;
    p.vel.xyz += (a - p.vel.xyz * damp) * dt;
    p.pos.xyz += p.vel.xyz * dt;
    if (any(isnan(p.pos.xyz)) || dist > 60) { p.pos.xyz = goal; p.vel.xyz = 0; }
    p.col += (g.color - p.col) * (1 - exp(-dt * 5.5));
    P[i] = p;
}

struct PointV {
    float4 pos [[position]];
    float size [[point_size]];
    float4 col;          // rgb, weight
};

vertex PointV pointVertex(uint i [[vertex_id]], const device Particle* P [[buffer(0)]], const device Target* T [[buffer(1)]],
                          constant FrameU& U [[buffer(2)]], const device Group* G [[buffer(3)]],
                          constant Impulse* I [[buffer(4)]], constant uint& nImp [[buffer(5)]]) {
    Particle p = P[i];
    Target t = T[i];
    Group g = G[t.group];
    PointV o;
    float gain = p.col.a;
    if (gain <= .0005) { o.pos = float4(0, 0, -9, 1); o.size = 0; o.col = 0; return o; }
    float4 view = U.view * float4(p.pos.xyz, 1);
    float dist = max(-view.z, .02);
    o.pos = U.proj * view;
    float s = sin(g.shift.w), c = cos(g.shift.w);
    float3 n = float3(t.nrmPhase.xyz);
    n = float3(n.x * c + n.z * s, n.y, -n.x * s + n.z * c);
    float3 V = normalize(U.cam.xyz - p.pos.xyz);
    float nv = dot(n, V);
    float day = U.clock.z;

    // travelling pulse along the point's own u coordinate
    float ph = fract(float(t.u) - U.clock.x * g.motion.y + float(t.nrmPhase.w));
    float pulse = pow(ph, 14.0) * g.motion.z;
    float tw = .82 + .18 * sin(U.clock.x * (1.0 + 2.0 * p.pos.w) + p.pos.w * 40.0);

    float w = gain * float(t.shade) * tw * (1 + pulse * 5.0);
    float facing = smoothstep(-.12, .35, nv);
    w *= mix(1.0, facing, g.form.x);
    float lit = saturate(dot(n, normalize(U.sun.xyz)) * .6 + .45);
    float rim = pow(1 - saturate(nv), 3.0);
    float surf = mix(.25 + 1.1 * rim + .35 * lit, .35 + .95 * (1 - lit) + .5 * rim, day);
    w *= mix(1.0, surf, g.form.y);

    float3 col = p.col.rgb;
    for (uint k = 0; k < nImp; k++) {
        float3 d = p.pos.xyz - I[k].posRadius.xyz;
        float q = exp(-dot(d, d) / max(I[k].posRadius.w * I[k].posRadius.w, 1e-5)) * I[k].color.a;
        w += q * float(t.shade) * .9;
        col = mix(col, I[k].color.rgb, saturate(q));
    }
    float px = t.size * U.lens.z * g.form.w * (1 + pulse * .8) * U.cam.w * U.res.y * .5 / dist;
    float coc = abs(dist - U.lens.x) / dist * U.lens.y * U.res.y * .03;
    float full = px + coc;
    // energy-preserving: a point spread over more pixels gets dimmer
    w *= (px * px) / max(full * full, .3);
    float shown = clamp(full, 1.35, 90.0);
    w *= min(1.0, full * full / (shown * shown));
    w *= smoothstep(.05, .35, dist);
    o.size = shown * 1.6;
    o.col = float4(col, w * U.lens.w);
    return o;
}

fragment float4 pointFragment(PointV in [[stage_in]], float2 pc [[point_coord]]) {
    float2 d = pc * 2 - 1;
    float r2 = dot(d, d);
    if (r2 > 1) discard_fragment();
    float soft = in.size > 9 ? mix(exp(-r2 * 3.2), smoothstep(1.0, .82, sqrt(r2)) * .55, saturate((in.size - 9) / 30))
                             : exp(-r2 * 3.2);
    float w = in.col.a * soft;
    return float4(in.col.rgb * w, w);
}

// ---------- glowing / inked lines ----------
struct Seg { float4 a, b, colA, colB, flow; };   // a.w,b.w widths; flow: speed, phase, pulse gain, softness
struct SegV { float4 pos [[position]]; float4 col; float2 uv; float4 flow; };

vertex SegV segVertex(uint vid [[vertex_id]], uint iid [[instance_id]], const device Seg* S [[buffer(0)]],
                      constant FrameU& U [[buffer(1)]]) {
    Seg s = S[iid];
    float2 q = float2(vid & 1, vid >> 1);
    float3 A = s.a.xyz, B = s.b.xyz;
    float3 P = mix(A, B, q.y);
    float w = mix(s.a.w, s.b.w, q.y);
    float3 dir = B - A;
    float3 V = U.cam.xyz - P;
    float dist = length(V);
    float3 side = normalize(cross(dir, V) + 1e-7);
    float minw = 1.1 * dist / (U.cam.w * U.res.y * .5);
    float ww = max(w, minw);
    SegV o;
    float3 W = P + side * (q.x * 2 - 1) * ww * 1.8 + normalize(dir + 1e-7) * (q.y * 2 - 1) * ww * .25;
    o.pos = U.viewProj * float4(W, 1);
    o.col = mix(s.colA, s.colB, q.y);
    o.col.a *= min(1.0, w / minw);
    o.uv = float2(q.x * 2 - 1, q.y);
    o.flow = s.flow;
    return o;
}
fragment float4 segFragment(SegV in [[stage_in]], constant FrameU& U [[buffer(1)]]) {
    float x = in.uv.x * 1.8;
    float core = exp(-x * x * 2.2);
    float ph = fract(in.uv.y * .0 + in.flow.y - U.clock.x * in.flow.x);
    float pulse = pow(1 - abs(ph * 2 - 1), 10.0) * in.flow.z;
    float w = in.col.a * core * (1 + pulse * 6);
    return float4(in.col.rgb * w, w);
}
