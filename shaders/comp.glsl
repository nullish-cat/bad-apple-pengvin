#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
layout(local_size_x=8,local_size_y=8) in;
layout(set=0,binding=0) uniform sampler2D tex[15];
layout(set=0,binding=1,r16f) uniform image2D img[15];
layout(set=0,binding=4,rgba8) uniform writeonly image2D target;
layout(push_constant) uniform P{ivec4 a;vec4 b;};
#define SIZE textureSize(tex[0],0)
