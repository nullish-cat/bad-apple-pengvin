#version 460
layout(push_constant) uniform P{vec4 r0,r1,r2,proj,misc;};
layout(location=0) in float dist;
layout(location=0) out float o;
void main(){o=(misc.y>0.&&dist<misc.y)?0.:misc.x;}
