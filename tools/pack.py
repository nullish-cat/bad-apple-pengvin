"""Pack baked strips into film.bin. Little-endian; every section is u32/f32."""
import sys,os,json,struct,numpy as np,time
from concurrent.futures import ProcessPoolExecutor
S='/tmp/claude-1000/s/456378945249/scratchpad'; B=S+'/bake'; R='/tmp/ba3d/repo'
sys.path.insert(0,R+'/src'); os.chdir(R)
import exposure, lunar_fx
PAD=8
CAMS={}
def ramp(t,a,b):
    u=min(max((t-a)/(b-a),0.),1.); return u*u*(3-2*u)
def geo(cam):
    if cam not in CAMS:
        g=np.load(f'{B}/geo_{cam}.npz'); k=np.load(f'{B}/key_{cam}.npz')
        names=[str(x) for x in g['names']]; kn=[str(x) for x in k['names']]
        G={}
        for i,n in enumerate(names): G[n]=[g[f'v{i}'].reshape(-1,3),g[f't{i}'],None]
        for i,n in enumerate(kn): G[n][0]=k[f'b{i}'].reshape(-1,3); G[n][2]=k[f'k{i}'].reshape(k[f'k{i}'].shape[0],-1,3)
        CAMS[cam]=G
    return CAMS[cam]
SCENECAM=[0,1,2,3,4,5,6,7,7,7,7,7,8,8,8,8,9,10,10,11,12,13,13,13,13]+[14]*17
shut=json.load(open('project/shutter.json'))
ORIG=(6106,4201,3594,3325,2960,2541,2356,1741,1091,856,802,532,445,367,211,1)
def post_rows(meta,frames,pv,cam,cp,mk):
    """24 floats a frame: see `Post` in film.rs."""
    out=np.zeros((len(frames),40),np.float32); idx={int(f):i for i,f in enumerate(frames)}
    def bg_at(d):
        i=min(max(d-frames[0],0),len(frames)-1); a=int(i); u=i-a; b=min(a+1,len(frames)-1); return pv[a]*(1-u)+pv[b]*u
    for i,d in enumerate(frames):
        f=(d+1)/2; t=(f-1)/30; r=out[i]; split,bg,glow,blur,diag=[float(x) for x in pv[i]]
        sh=max([v for l,q,v in shut[meta['exposure']] if l<=(d-1)/60<=q]+[0.]); fx=exposure.engine(f)
        off=exposure.trace(f,sh,fx); ech=[]; mode=0
        if len(off)>=2 and off[0]:
            if 6272<=f<6286: mode=3; ech=[(2*k*off[0],al) for k,al in enumerate(off[1:],1)]
            elif not .09<bg<.91:
                br=bg<.5
                if hasattr(fx,'polarity'): br=fx.polarity(f,br)
                mode=1 if br else 2; org=next((n for n in ORIG if f>=n),1)
                for k,al in enumerate(off[1:],1):
                    s=f-k*off[0]
                    if s<org: break
                    if al<.001: continue
                    q=bg_at(2*s-1)
                    if abs(bg-q[1])>.035 or abs(split-q[0])>.15: break
                    ech.append((2*k*off[0],al))
        bl=exposure.defocus(f,blur)
        r[0:6]=[split,bg,glow if glow>.001 else 0,min(50,bl) if bl>.03 else 0,diag,mode if ech else 0]
        r[6]=len(ech)
        for k,(a,b) in enumerate(ech): r[7+2*k:9+2*k]=a,b
        # halo of the light arc: amount (negative = darkens)
        name=fx.__name__ if fx else ''
        if name=='scarlet_fx' and 1712<=f<1741: r[17]=-1
        if name=='middle_fx' and 1741<=f<1837: r[17]=(1-.44*ramp(f,1751,1767))*(1-ramp(f,1829,1837))
        if name=='middle_fx' and 1754<f<1883: r[18]=ramp(f,1754,1760)*(1-ramp(f,1880,1883))*1.75
        if name=='middle_fx' and 3742<f<3752 and meta['mark']:
            p=np.linalg.inv(cam[i].reshape(4,4))@np.append(mk[i],1); w=float(cp[i][1])
            r[19:22]=[p[0]/w+.5,.5-p[1]/w*4/3,ramp(f,3742,3743)*(1-ramp(f,3747,3752))]
        if meta['chapter']=='lunar':
            if 87.45<=t<94.65:
                r[22]=1; r[23]=t; r[24]=ramp(t,91.26,91.83)*(1-ramp(t,92.57,92.99))
                pl=lunar_fx.locate('palms',t) if t<91.6 else None
                for s,(side,ig) in enumerate(((-1,87.48),(1,89.35))):
                    if t<ig: continue
                    if t<91.6:
                        cx,cy,rad=pl[s]; ra=rad*(.21*ramp(t,ig,ig+.15)+.79*ramp(t,ig+.08,ig+.49)); ra*=1+1.1*ramp(t,90.24,90.96)+2.9*ramp(t,90.87,91.58)
                        cy+=max(0,ra-rad)*1.06; cx+=(256+side*155-cx)*ramp(t,91.,91.6)
                    else:
                        q=ramp(t,92.44,93.16) if s==0 else ramp(t,94.07,94.62); ra=312*(1-q*.56); cx=256+side*(181-19*ramp(t,92.41,92.81)+427*q); cy=632-141*q
                    r[25+3*s:28+3*s]=cx,cy,ra
            elif 98.315<=t<110.8:
                cx,cy,ra=256.,192.,210.
                if t>=98.6:
                    w=ramp(t,98.6,98.67); u,v,z=lunar_fx.locate('moon',t); cx+=w*(u-cx); cy+=w*(v-cy); ra+=w*(z-ra)
                r[22]=2; r[23]=t; r[24]=ramp(t,98.315,98.635); r[25:28]=cx,cy,ra; r[28]=ramp(t,109.05,109.86)*(1-ramp(t,110.38,110.8))
    return out
def strip(si):
    z=np.load(f'{B}/s{si:02d}.npz'); W=np.load(f'{B}/w{si:02d}.npy'); meta=json.loads(str(z['strip'])); G=geo(CN[SCENECAM[si]])
    M=z['M'].reshape(len(z['frames']),-1,4,4); cam=z['cam'].reshape(-1,4,4); cp=z['cp']; F,O=M.shape[:2]
    mesh=[str(x) for x in z['mesh']]; tones=z['tones']; names=[str(x) for x in z['names']]
    V=np.linalg.inv(cam); view=np.einsum('fij,fojk->foik',V[:,:3],M).astype(np.float32)
    lo=np.empty((F,O,3),np.float32); hi=lo.copy(); kcol={}; c=0
    for i,k in z['keyed']: kcol[int(i)]=(c,int(k)); c+=int(k)
    for o,m in enumerate(mesh):
        v,_,K=G[m]; lo[:,o]=v.min(0); hi[:,o]=v.max(0)
        if o in kcol:
            a,k=kcol[o]; w=W[:,a:a+k]; dl=K.min(1); dh=K.max(1)
            lo[:,o]+=np.minimum(w[...,None]*dl,w[...,None]*dh).sum(1); hi[:,o]+=np.maximum(w[...,None]*dl,w[...,None]*dh).sum(1)
    C=np.stack([np.where([b>>a&1 for a in range(3)],hi,lo) for b in range(8)],2)  # F,O,8,3
    P=np.einsum('foij,fobj->fobi',view[...,:3],C)+view[:,:,None,:,3]
    persp=cp[:,0]>0
    hw=np.where(persp,0.5*np.abs(cp[:,3])/cp[:,2],0.5*cp[:,1])[:,None,None]
    d=np.where(persp[:,None,None],np.maximum(-P[...,2],1e-3),1.); m=1.04
    sx=cp[:,4][:,None,None]*2*hw; sy=cp[:,5][:,None,None]*2*hw
    x=P[...,0]-sx*d; y=P[...,1]-sy*d; X=hw*d*m; Y=hw*.75*d*m; near=np.where(persp,cp[:,6],0.)[:,None,None]
    vis=~((x>X).all(2)|(x<-X).all(2)|(y>Y).all(2)|(y<-Y).all(2)|(P[...,2]>-near).all(2))
    vis&=np.abs(np.linalg.det(M[:,:,:3,:3].astype('f8')))>1e-15
    vis&=(P[...,0].max(2)-P[...,0].min(2)>1e-7)
    rows=[]; mats=[]; wts=[]; mo=wo=0; tri=np.zeros(F)
    # depth statistics of what is on screen, for the stage view
    zc=-np.clip(P[...,2],None,0).mean(2)
    for o in np.nonzero(vis.any(0))[0]:
        f=np.nonzero(vis[:,o])[0]; a=max(0,f[0]-1); b=min(F-1,f[-1]+1); T=M[a:b+1,o,:3].reshape(-1,12)
        tri[vis[:,o]]+=len(G[mesh[o]][1])/3
        st=np.abs(T-T[0]).max()<1e-7
        if st: T=T[:1]
        ks=[]
        if o in kcol:
            c,k=kcol[o]
            for j in range(k):
                w=W[a:b+1,c+j]
                if np.abs(w).max()>1e-5 and np.abs(G[mesh[o]][2][j]).max()>1e-7: ks.append((j,wo)); wts.append(w); wo+=len(w)
        rows.append((mesh[o],int(tones[o]),int(names[o].startswith('Light arc')),a,b-a+1,int(st),mo,ks,vis[a:b+1,o])); mats.append(T.astype(np.float32)); mo+=len(T)
    # span bits: per-frame visibility within each span
    post=post_rows(meta,z['frames'],z['pv'],cam,cp,z['mk'])
    return si,meta,int(z['frames'][0]),F,rows,np.concatenate(mats) if mats else np.zeros((0,12),np.float32),np.concatenate(wts) if wts else np.zeros(0,np.float32),V[:,:3].reshape(F,12).astype(np.float32),cp,post,tri
import glob
CN={}
for p in glob.glob(B+'/geo_*.npz'):
    n=os.path.basename(p)[4:-4]
    if n.count('.')<=1 and not n.split('.')[-1].isdigit() or n=='Lens' or (n.startswith('Lens.') and len(n)==8): CN[0 if n=='Lens' else int(n[5:])]=n
if __name__=='__main__':
    t0=time.time()
    assert sorted(CN)==list(range(15)),CN
    with ProcessPoolExecutor(5) as ex: res=list(ex.map(strip,range(42)))
    print('strips',round(time.time()-t0,1),'s')
    used={}; ukeys={}
    for si,meta,f0,F,rows,*_ in res:
        for r in rows:
            q=(SCENECAM[si],r[0]); used.setdefault(q,len(used)); ukeys.setdefault(q,set()).update(j for j,_ in r[7])
    verts=[];idx=[];keyi=[];keyd=[];mt=[];kt=[]; nv=ni=nk=0; keymap={}
    for q,mi in used.items():
        v,t,K=geo(CN[q[0]])[q[1]]; k0=len(kt)
        for j in sorted(ukeys[q]):
            n=np.nonzero(np.abs(K[j]).max(1)>1e-7)[0]; keymap[(mi,j)]=len(kt); kt.append((nk,len(n))); keyi.append(n.astype(np.uint32)); keyd.append(K[j][n]); nk+=len(n)
        mt.append((nv,len(v),ni,len(t),k0,len(kt)-k0)); verts.append(v); idx.append(t.astype(np.uint32)); nv+=len(v); ni+=len(t)
    secs=[]
    def add(tag,a): secs.append((tag.encode().ljust(4),np.ascontiguousarray(a)))
    add('MESH',np.array(mt,np.uint32)); add('VERT',np.concatenate(verts).astype(np.float32)); add('INDX',np.concatenate(idx))
    add('KEYT',np.array(kt,np.uint32)); add('KEYI',np.concatenate(keyi)); add('KEYD',np.concatenate(keyd).astype(np.float32))
    st=[];ob=[];ok=[];vb=[];mats=[];wts=[];cams=[];cps=[];posts=[]; no=nok=nm=nw=nf=nvb=0
    for si,meta,f0,F,rows,m,w,V,cp,post,tri in res:
        st.append((f0,F,meta['first'],meta['last'],no,len(rows),nf,si))
        for mesh,tone,arc,a,n,s,mo,ks,vis in rows:
            mi=used[(SCENECAM[si],mesh)]; ob.append((mi,tone|arc<<8|s<<9,a,n,nm+mo,nok,len(ks),nvb)); nok+=len(ks)
            ok+=[(keymap[(mi,j)],nw+wo) for j,wo in ks]; vb.append(vis.astype(np.uint8)); nvb+=len(vis)
        no+=len(rows); nf+=F; nm+=len(m); nw+=len(w); mats.append(m); wts.append(w); cams.append(V); cps.append(cp); posts.append(post)
        print(f"{si:2d} {meta['name']:28s} objs {len(rows):5d} tris/frame mean {tri.mean():9.0f} max {tri.max():9.0f} mats {len(m)*48/1e6:6.1f}MB")
    bits=np.packbits(np.concatenate(vb),bitorder='little'); bits=np.pad(bits,(0,-len(bits)%4))
    add('STRP',np.array(st,np.int32).view(np.uint32)); add('OBJS',np.array(ob,np.uint32)); add('OKEY',np.array(ok,np.uint32).reshape(-1,2)); add('VISB',bits.view(np.uint32))
    add('MATS',np.concatenate(mats)); add('WGTS',np.concatenate(wts)); add('CAMS',np.concatenate(cams)); add('CAMP',np.concatenate(cps)); add('POST',np.concatenate(posts))
    add('NOIS',lunar_fx.texture())
    with open(S+'/film.raw','wb') as f:
        f.write(b'BA3D'+struct.pack('<II',1,len(secs)))
        for t,a in secs: f.write(t+struct.pack('<I',a.size)); 
        for t,a in secs: f.write(a.tobytes()); print(t,a.shape,round(a.nbytes/1e6,1),'MB')
    print('total',round(os.path.getsize(S+'/film.raw')/1e6,1),'MB',round(time.time()-t0,1),'s')
