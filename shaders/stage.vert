#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
layout(location=0) in vec3 p;
layout(push_constant) uniform P{vec4 r0,r1,r2,proj,misc;};
layout(location=0) out vec4 local;
layout(location=1) out vec4 place;
out gl_PerVertex{vec4 gl_Position;float gl_ClipDistance[5];};
void main(){
    vec4 q=vec4(p,1);
    if(misc.z>0.){ // a wall of the stage itself, already in stage space
        local=vec4(dot(r0,q),dot(r1,q),dot(r2,q),1);
        for(int i=0;i<5;i++)gl_ClipDistance[i]=1.;
    }else{
        vec3 v=vec3(dot(r0,q),dot(r1,q),dot(r2,q));float d=-v.z;
        if(proj.z>0.){
            local=vec4(v.x*proj.x*.5,v.y*proj.y*.375,fr.zmap.x*d+fr.zmap.y,d);
            gl_ClipDistance[4]=d-proj.z;
        }else{
            float z=fr.zmap.x*d+fr.zmap.y,over=fr.look.x*.12;
            if(z<-fr.look.x){float x=-fr.look.x-z;z=-fr.look.x-over*x/(x+1.);}
            if(z>0.)z=over*z/(z+1.);
            local=vec4(v.x*proj.x*.5,v.y*proj.y*.375,z,1);
            gl_ClipDistance[4]=d;
        }
        gl_ClipDistance[0]=.5*local.w-local.x;gl_ClipDistance[1]=.5*local.w+local.x;
        gl_ClipDistance[2]=.375*local.w-local.y;gl_ClipDistance[3]=.375*local.w+local.y;
    }
    place=fr.world*local;
    gl_Position=fr.vp*local;
}
