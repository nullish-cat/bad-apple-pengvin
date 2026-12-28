#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "inside.glsl"
#include "gate.glsl"
layout(location=0) in vec3 p;
layout(location=1) in vec3 pwas;
layout(location=2) in vec3 normal;
layout(location=0) out vec4 local;
layout(location=1) out vec4 place;
layout(location=2) out vec4 now;
layout(location=3) out vec4 was;
layout(location=4) out vec3 leans;
out gl_PerVertex{vec4 gl_Position;float gl_ClipDistance[5];};
void main(){
    float front,unused;
    local=onstage(p,r0,r1,r2,proj,fr.zmap,front);
    was=fr.was*onstage(pwas,p0,p1,p2,ex.lenswas,fr.zwas,unused);
    bool wall=misc.z>0.;
    gl_ClipDistance[0]=wall?1.:.5*local.w-local.x;gl_ClipDistance[1]=wall?1.:.5*local.w+local.x;
    gl_ClipDistance[2]=wall?1.:.375*local.w-local.y;gl_ClipDistance[3]=wall?1.:.375*local.w+local.y;
    gl_ClipDistance[4]=front;
    place=fr.world*local;
    vec3 l=misc.z>0.?vec3(0):mat3(fr.world)*leaning(normal,r0,r1,r2,p,proj,fr.zmap);
    leans=l==vec3(0)?l:normalize(l);
    now=ex.still*local;
    gl_Position=fr.vp*local;
}
