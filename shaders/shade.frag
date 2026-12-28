#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "inside.glsl"
layout(location=0) out vec4 keep;
// The stage's shadow on the game's world: what is left of the light there.
void main(){
    float z=texelFetch(thedepth,ivec2(gl_FragCoord.xy),0).x;
    if(z<1e-5)discard;
    vec2 v=(gl_FragCoord.xy-ex.size.zw)/ex.size.xy*2.-1.;
    vec3 at=(ex.ahead.xyz+v.x*ex.right.xyz-v.y*ex.up.xyz)*(ex.ahead.w/z);
    float gone=shaded((ex.fromeye*vec4(at,1)).xyz,.003);
    if(gone<=0.)discard;
    keep=vec4(mix(vec3(1),vec3(.36,.40,.48),gone*ex.sun.w),1);
}
