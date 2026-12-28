#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
layout(push_constant) uniform P{vec4 r0,r1,r2,proj,misc;};
layout(location=0) in vec4 local;
layout(location=1) in vec4 place;
layout(location=0) out vec4 o;
void main(){
    vec3 at=place.xyz/place.w,l=local.xyz/local.w;
    vec3 n=normalize(cross(dFdx(at),dFdy(at))),e=normalize(fr.eye.xyz-at);
    if(dot(n,e)<0.)n=-n;
    vec2 uv=vec2(l.x+.5,.5-l.y/.75);
    vec3 key=normalize(mat3(fr.world)*vec3(-.45,.75,.65));
    float lam=max(0.,dot(n,key)),rim=pow(1.-max(0.,dot(n,e)),3.);
    vec3 c;
    if(misc.z>1.5)c=vec3(.035)+vec3(.09)*lam+vec3(.16,.02,.04)*rim;
    else{
        float v=lunar(invert(misc.x,uv,1080.),uv);
        bool wall=misc.z>0.;
        vec3 dark=wall?vec3(.012):vec3(.020,.021,.027)+vec3(.115,.118,.135)*lam+vec3(.26,.26,.31)*rim;
        vec3 light=wall?vec3(.93):vec3(.60,.61,.65)+vec3(.40,.39,.35)*lam;
        c=mix(dark,light,v);
    }
    o=vec4(c*fr.look.z,1)*fr.look.y;
}
