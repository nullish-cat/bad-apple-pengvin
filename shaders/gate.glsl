// Puts a vertex of the film on the stage, now and a frame ago.
layout(push_constant) uniform P{vec4 r0,r1,r2,proj,misc,p0,p1,p2;};
vec4 onstage(vec3 p,vec4 a,vec4 b,vec4 c,vec4 lens,vec4 zmap,out float front){
    vec4 q=vec4(p,1);vec3 v=vec3(dot(a,q),dot(b,q),dot(c,q));
    front=1.;
    if(misc.z>0.)return vec4(v,1);
    float d=-v.z,z=zmap.x*d+zmap.y;
    if(lens.z>0.){front=d-lens.z;return vec4(v.x*lens.x*.5,v.y*lens.y*.375,z,d);}
    float over=fr.look.x*.12;
    if(z<-fr.look.x){float x=-fr.look.x-z;z=-fr.look.x-over*x/(x+1.);}
    if(z>0.)z=over*z/(z+1.);
    front=d;
    return vec4(v.x*lens.x*.5,v.y*lens.y*.375,z,1);
}

// A normal of the film's space on the stage: across the two directions along the surface.
vec3 leaning(vec3 n,vec4 a,vec4 b,vec4 c,vec3 p,vec4 lens,vec4 zmap){
    if(dot(n,n)<=0.)return vec3(0);
    n=normalize(n);
    vec3 s=normalize(abs(n.x)<.7?cross(n,vec3(1,0,0)):cross(n,vec3(0,1,0))),t=cross(n,s);
    vec4 q=vec4(p,1);float x=dot(a,q),y=dot(b,q),d=-dot(c,q);
    vec3 to[2];
    for(int i=0;i<2;i++){
        vec3 k=i==0?s:t,v=vec3(dot(a.xyz,k),dot(b.xyz,k),-dot(c.xyz,k));
        if(lens.z>0.)to[i]=vec3((v.x*d-x*v.z)*lens.x*.5,(v.y*d-y*v.z)*lens.y*.375,-zmap.y*v.z)/(d*d);
        else to[i]=vec3(v.x*lens.x*.5,v.y*lens.y*.375,zmap.x*v.z);
    }
    return cross(to[0],to[1]);
}
