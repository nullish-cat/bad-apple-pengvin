#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "inside.glsl"
#include "gate.glsl"
layout(location=0) in vec3 p;
out gl_PerVertex{vec4 gl_Position;float gl_ClipDistance[5];};
void main(){
    float front;
    vec4 local=onstage(p,r0,r1,r2,proj,fr.zmap,front);
    bool wall=misc.z>0.;
    gl_ClipDistance[0]=wall?1.:.5*local.w-local.x;gl_ClipDistance[1]=wall?1.:.5*local.w+local.x;
    gl_ClipDistance[2]=wall?1.:.375*local.w-local.y;gl_ClipDistance[3]=wall?1.:.375*local.w+local.y;
    gl_ClipDistance[4]=front;
    gl_Position=ex.tosun*local;
}
