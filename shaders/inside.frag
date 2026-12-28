#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "inside.glsl"
layout(push_constant) uniform P{vec4 r0,r1,r2,proj,misc,p0,p1,p2;};
layout(location=0) in vec4 local;
layout(location=1) in vec4 place;
layout(location=2) in vec4 now;
layout(location=3) in vec4 was;
layout(location=4) in vec3 leans;
layout(location=0) out vec4 color;
layout(location=1) out vec2 motion;
void main(){
    vec3 at=place.xyz/place.w,l=local.xyz/local.w;
    vec3 n=normalize(cross(dFdx(at),dFdy(at))),e=normalize(-at);
    if(dot(n,e)<0.)n=-n;
    vec3 flat_=n;
    // Smooth, but for edges meant to be hard.
    if(dot(leans,leans)>.01){
        vec3 s=normalize(leans);float with=dot(s,n);
        if(abs(with)>.6)n=normalize(mix(n,with<0.?-s:s,smoothstep(.6,.75,abs(with))));
    }
    float wide=length(fr.world[0].xyz),lam=max(0.,dot(n,ex.sun.xyz));
    vec3 q=(ex.fromeye*vec4(at+flat_*.006*wide,1)).xyz;
    vec3 tint=lv.sky.w>.5?mix(vec3(1),lv.sky.rgb,mix(.6,.35,ex.sun.w)):vec3(1);
    float sun=ex.sun.w*lam*(1.-shaded(q,.002)),sky=.55+.45*n.z;
    vec3 lit=mix(1.,.46,ex.sun.w)*sky*tint+.75*sun*vec3(1.05,1.,.92);     // about 1 on white in full light
    float tone;
    if(misc.z>1.5)tone=.045;
    else{
        vec2 uv=vec2(l.x+.5,.5-l.y/.75);
        float v=lunar(invert(misc.x,uv,1080.),uv);
        tone=misc.z>0.?mix(.012,.90,v):mix(.028,.90,v);
    }
    color=vec4(lv.white*tone*lit,1);
    motion=(was.xy/was.w-now.xy/now.w)*.5*ex.size.xy;
}
