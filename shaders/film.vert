#version 460
layout(location=0) in vec3 p;
layout(push_constant) uniform P{vec4 r0,r1,r2,proj,misc;};
layout(location=0) out float dist;
void main(){
    vec4 q=vec4(p,1);vec3 v=vec3(dot(r0,q),dot(r1,q),dot(r2,q));
    dist=-v.z;
    if(proj.z>0.){gl_Position=vec4(v.x*proj.x,-v.y*proj.y,proj.z,-v.z);gl_ClipDistance[0]=proj.w+v.z;}
    else{gl_Position=vec4(v.x*proj.x,-v.y*proj.y,1.+v.z/200.,1.);gl_ClipDistance[0]=1.;}
}
