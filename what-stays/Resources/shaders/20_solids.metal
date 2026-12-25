// ---------- solids: instanced primitives and the anatomical meshes ----------
struct Inst { float4 posEm; float4 scaleRough; float4 quat; float4 color; };   // color.a = dissolve
struct SolidV { float4 pos [[position]]; float3 P; float3 N; float4 color; float2 er; float cav; float3 local; };
struct SolidOut { float4 color [[color(0)]]; };

inline float3 qrot(float4 q, float3 v) { return v + 2 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }

vertex SolidV instVertex(uint vid [[vertex_id]], uint iid [[instance_id]], const device packed_float3* V [[buffer(0)]],
                         const device Inst* I [[buffer(1)]], constant FrameU& U [[buffer(2)]]) {
    Inst s = I[iid];
    float3 p = V[vid * 2], n = V[vid * 2 + 1];
    SolidV o;
    o.local = p;
    o.P = qrot(s.quat, p * s.scaleRough.xyz) + s.posEm.xyz;
    o.N = normalize(qrot(s.quat, n / max(s.scaleRough.xyz, 1e-5)));
    o.pos = U.viewProj * float4(o.P, 1);
    o.color = s.color;
    o.er = float2(s.posEm.w, s.scaleRough.w);
    o.cav = 0;
    return o;
}

fragment SolidOut solidFragment(SolidV in [[stage_in]], constant FrameU& U [[buffer(2)]], bool ff [[front_facing]]) {
    if (in.color.a < .999) {
        float n = gnoise(in.P * 26) * .5 + .5;
        if (n > in.color.a * 1.1 - .05) discard_fragment();
    }
    float3 N = normalize(in.N);
    if (dot(N, U.cam.xyz - in.P) < 0) N = -N;
    SolidOut o;
    o.color = float4(shadeSolid(U, in.P, N, in.color.rgb, in.er.y, in.er.x, 1.0), 1);
    return o;
}

struct MeshU { float4x4 model; float4 color; float4 deep; float4 look; };  // look: presence, xray, roughness, emissive
struct MeshVtx { packed_float3 p; packed_float3 n; float depth; };

vertex SolidV meshVertex(uint vid [[vertex_id]], const device MeshVtx* V [[buffer(0)]], constant MeshU& M [[buffer(1)]],
                         constant FrameU& U [[buffer(2)]]) {
    MeshVtx v = V[vid];
    SolidV o;
    o.local = float3(v.p);
    o.P = (M.model * float4(float3(v.p), 1)).xyz;
    o.N = normalize((M.model * float4(float3(v.n), 0)).xyz);
    o.pos = U.viewProj * float4(o.P, 1);
    o.color = M.color;
    o.er = float2(M.look.w, M.look.z);
    o.cav = v.depth;
    return o;
}

fragment SolidOut meshFragment(SolidV in [[stage_in]], constant MeshU& M [[buffer(1)]], constant FrameU& U [[buffer(2)]]) {
    float pres = M.look.x;
    if (pres < .999) {
        float n = gnoise(in.local * 9) * .5 + .5 + gnoise(in.local * 40) * .12;
        if (n > pres * 1.25 - .1) discard_fragment();
    }
    float3 N = normalize(in.N);
    if (dot(N, U.cam.xyz - in.P) < 0) N = -N;
    float cav = saturate(in.cav);
    float3 alb = mix(M.color.rgb, M.deep.rgb, cav * cav);
    float ao = mix(1.0, .30, cav);
    SolidOut o;
    o.color = float4(shadeSolid(U, in.P, N, alb, M.look.z, M.look.w, ao), 1);
    return o;
}

// glassy, additive version for looking through the cortex
fragment float4 meshXray(SolidV in [[stage_in]], constant MeshU& M [[buffer(1)]], constant FrameU& U [[buffer(2)]]) {
    float3 N = normalize(in.N), V = normalize(U.cam.xyz - in.P);
    float f = 1 - abs(dot(N, V));
    float w = (pow(f, 2.6) * .55 + pow(f, 9.0) * .8 + .012) * (1 - .72 * saturate(in.cav)) * M.look.y;
    return float4(M.color.rgb * w, w);
}
