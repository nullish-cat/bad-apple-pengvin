// The film's own post values for this frame, and the light effects of `lunar_fx.py`.
layout(std430, set=0, binding=2) readonly buffer Frame {
    mat4 vp;        // stage -> clip
    mat4 world;     // stage -> world
    vec4 eye;       // camera in the world
    vec4 zmap;      // a, b: stage z = a*d + b (over d in perspective); near, far kept linear
    vec4 look;      // wall depth, alpha, exposure, 1 on the first picture
    mat4 was;       // stage -> clip a frame ago, and its zmap: only inside the game's frame
    vec4 zwas;
    float post[40];
} fr;
layout(std430, set=0, binding=3) readonly buffer Noise { float noise[65536]; };
#define SPLIT fr.post[0]
#define BG fr.post[1]
#define GLOW fr.post[2]
#define BLUR fr.post[3]
#define DIAG fr.post[4]
#define EMODE int(fr.post[5]+.5)
#define ECOUNT int(fr.post[6]+.5)
#define EALPHA(i) fr.post[8+2*(i)]
#define HALO fr.post[17]
#define DOF fr.post[18]
#define WAVE vec3(fr.post[19],fr.post[20],fr.post[21])
#define LUNAR int(fr.post[22]+.5)

float ramp(float t,float a,float b){float u=clamp((t-a)/(b-a),0.,1.);return u*u*(3.-2.*u);}

// uv: 0..1 across the film gate, top-left origin; h: gate height in pixels.
float invert(float v,vec2 uv,float h){
    if(uv.x>=max(0.,SPLIT))v=1.-v;
    if(DIAG>=1.01)v=1.-v;
    else if(DIAG>-.83){
        float w=h*4./3.;
        float mixv=clamp((uv.y*h-DIAG*h-.535*uv.x*w)/(34.*w/512.)+.5,0.,1.);
        v=v*mixv+(1.-v)*(1.-mixv);
    }
    return v;
}
float cell(int x,int y){return noise[(y&255)*256+(x&255)];}
float grain(float x,float y){
    float a=floor(x),b=floor(y),u=x-a,v=y-b;int i=int(a),j=int(b);
    return mix(mix(cell(i,j),cell(i+1,j),u),mix(cell(i,j+1),cell(i+1,j+1),u),v);
}
float fire(float val,vec2 g,vec3 c,float phase,float t){
    float r=c.z;
    if(r<.3||g.y<c.y-6.*r||g.y>c.y+.62*r||abs(g.x-c.x)>2.1*r)return val;
    float nt=phase+t*3.27,raw=(g.x-c.x)/r,edge=2.1-abs(raw);
    float strength=.39*(1.-.61*ramp(t,91.27,92.29)+.06*ramp(t,92.41,93.01));
    float v=(c.y-g.y)/r,u=raw+.14*grain(raw+phase+nt*.42,v-nt)*v;
    float d=(u*1.12)*(u*1.12)+((v-1.22)*.57)*((v-1.22)*.57);
    float turb=grain(u*2.+nt*.19,v*1.2-nt*1.3)+.58*grain(u*4.-nt*.51,v*2.1-nt*2.86)+.32*grain(u*11.+nt*.35,v*5.-nt*6.5);
    float energy=1.12-d*.77+turb*(1.+.359*v)*strength;
    float m=min(v-.74,0.)*1.52,base=1.13-u*u-m*m;
    energy=max(energy,base*clamp(2.08-1.38*v,0.,1.));
    float lower=v+.059-.311*u*u+turb*.18;
    float op=clamp(energy*1.48,0.,1.)*clamp(lower*(3.3-1.7*ramp(t,90.,91.)),0.,1.)*clamp(edge*2.31,0.,1.);
    float halo=exp(-d*.84)*.34*clamp((lower+.60)*1.55,0.,1.)*clamp(edge*1.3,0.,1.);
    return max(val,op+(1.-op)*halo);
}
float lunar(float v,vec2 uv){
    if(LUNAR==0)return v;
    vec2 g=uv*vec2(512.,384.);float t=fr.post[23];
    if(LUNAR==1){
        for(int s=0;s<2;s++)v=fire(v,g,vec3(fr.post[25+3*s],fr.post[26+3*s],fr.post[27+3*s]),float(s*144),t);
        return max(v,fr.post[24]);
    }
    float d=max(0.,distance(g,vec2(fr.post[25],fr.post[26]))-fr.post[27]);
    float glow=exp(-d/99.)*46.+exp(-d/17.)*112.+exp(-d/3.)*93.;
    glow+=fr.post[28]*(exp(-d/188.)*78.+exp(-d/42.)*48.);
    return max(v,min(255.,glow)*fr.post[24]/255.);
}
