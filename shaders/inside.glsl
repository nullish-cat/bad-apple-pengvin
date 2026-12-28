// What the passes inside the game's own frame share.
layout(std430, set=0, binding=6) readonly buffer Extra {
    mat4 still;     // stage -> clip, without the frame's jitter
    mat4 tosun;     // stage -> shadow map
    mat4 fromeye;   // place relative to the camera -> shadow map
    vec4 sun;       // toward it, in the world; its share of the light
    vec4 right;     // the camera's axes, as long as half the view is at 1 m
    vec4 up;
    vec4 ahead;     // with the near plane
    vec4 size;      // of the picture; its jitter, in pixels
    vec4 lenswas;   // the film's lens a frame ago
} ex;
#ifndef LEVEL
#define LEVEL readonly
#endif
layout(std430, set=0, binding=7) LEVEL buffer Level { vec4 sky; float white; } lv; // the sky's tint; how bright white is
layout(set=0, binding=0) uniform sampler2D thedepth;
layout(set=0, binding=1) uniform sampler2D thecolor;
layout(set=0, binding=4) uniform sampler2D sunmap;

// How much of the sun's light is kept from a place, given in the shadow map's space.
float shaded(vec3 q,float bias){
    vec2 uv=q.xy*.5+.5;
    if(any(lessThan(uv,vec2(.002)))||any(greaterThan(uv,vec2(.998))))return 0.;
    vec2 n=vec2(textureSize(sunmap,0)),at=uv*n-.5,f=fract(at);ivec2 i=ivec2(floor(at));
    float sum=0.;
    for(int y=-1;y<=2;y++)for(int x=-1;x<=2;x++){
        float w=(x==-1?1.-f.x:x==2?f.x:1.)*(y==-1?1.-f.y:y==2?f.y:1.);
        sum+=w*step(texelFetch(sunmap,i+ivec2(x,y),0).x,q.z-bias);
    }
    return sum/9.;
}
