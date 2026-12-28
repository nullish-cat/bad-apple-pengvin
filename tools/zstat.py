"""Depth range of what the film camera sees, per frame, for the stage view. Writes zrange.npy (F,2)."""
import ctypes as ct,numpy as np,struct,time
from concurrent.futures import ProcessPoolExecutor
S='/tmp/claude-1000/s/456378945249/scratchpad'
lib=ct.CDLL(S+'/refrepo/.cache/depth.so'); p=lambda a:ct.c_void_p(a.ctypes.data)
raw=np.memmap(S+'/film.raw',np.uint8,'r'); n=int(raw[8:12].view(np.uint32)[0]); D={}; o=12+8*n
for i in range(n):
    t=bytes(raw[12+8*i:16+8*i]).decode(); c=int(raw[16+8*i:20+8*i].view(np.uint32)[0]); D[t]=raw[o:o+4*c]; o+=4*c
F=lambda t,w,ty=np.float32:D[t].view(ty).reshape(-1,w)
MESH=F('MESH',6,np.uint32);VERT=F('VERT',3);INDX=D['INDX'].view(np.uint32);KEYT=F('KEYT',2,np.uint32);KEYI=D['KEYI'].view(np.uint32);KEYD=F('KEYD',3)
STRP=F('STRP',8,np.int32);OBJS=F('OBJS',8,np.uint32);OKEY=F('OKEY',2,np.uint32);MATS=F('MATS',12);WGTS=D['WGTS'].view(np.float32);CAMS=F('CAMS',12);CAMP=F('CAMP',8);POST=F('POST',40)
VIS=np.unpackbits(D['VISB'],bitorder='little')
W,H=160,120
def one(si):
    f0,nf,a,b,oo,no,cf,_=STRP[si]; R=np.full((nf,2),np.nan,np.float32)
    for i in range(0,nf,3):
        V=CAMS[cf+i].reshape(3,4); cp=CAMP[cf+i]; persp=cp[0]>0; cnt=[];T=[];X=[];I=[]
        res=W/cp[1]; P=np.array([[res,0,0,W*.5-.5],[0,-res,0,H*.5-.5],[0,0,res,0]]); V4=np.vstack([V,[0,0,0,1]])
        for q in OBJS[oo:oo+no]:
            k=i-int(q[2])
            if k<0 or k>=q[3] or not VIS[q[7]+k]: continue
            m=MESH[q[0]]; M=np.vstack([MATS[q[4]+(0 if q[1]>>9&1 else k)].reshape(3,4),[0,0,0,1]]); v=VERT[m[0]:m[0]+m[1]]
            if q[6]:
                v=v.copy()
                for kt,w0 in OKEY[q[5]:q[5]+q[6]]:
                    w=WGTS[w0+k]
                    if abs(w)>1e-5: s,c=KEYT[kt]; v[KEYI[s:s+c]]+=w*KEYD[s:s+c]
            cnt.append((m[1],m[3]//3,255)); T.append(((V4 if persp else np.vstack([P,[0,0,0,1]])@V4)@M)[:3].astype(np.float32)); X.append(v); I.append(INDX[m[2]:m[2]+m[3]].astype(np.int32))
        if not cnt: continue
        col=np.zeros((H,W),np.uint8); z=np.full((H,W),-1e12 if persp else -200*res,np.float32)
        cnt=np.array(cnt,np.int32);T=np.ascontiguousarray(np.array(T));X=np.ascontiguousarray(np.concatenate(X));I=np.ascontiguousarray(np.concatenate(I)); wk=np.empty((cnt[:,0].max(),3),np.float32)
        args=(W,H,p(col),p(z),len(cnt),p(cnt),p(T),p(X),p(I),p(wk),0)
        if persp:
            fo=W*cp[2]/abs(cp[3]); lib.perspective(*args,*[ct.c_float(x) for x in (fo,W*.5-.5,H*.5-.5,cp[6],cp[7])]); d=fo/(z[col>0]+fo/cp[6]+1)
        else: lib.draw(*args); d=-z[col>0]/res
        if len(d)>8: R[i]=np.percentile(d,[2,96])
    return si,R
if __name__=='__main__':
    t=time.time(); out=np.zeros((len(POST),2),np.float32)
    with ProcessPoolExecutor(8) as ex:
        for si,R in ex.map(one,np.argsort(-STRP[:,1])):
            cf,nf=STRP[si,6],STRP[si,1]; ok=~np.isnan(R[:,0]); x=np.arange(nf)
            if not ok.any(): R[:]=[1,2]
            else:
                for c in (0,1): R[:,c]=np.interp(x,x[ok],R[ok,c])
            out[cf:cf+nf]=R; w=CAMP[cf:cf+nf,1]; print(si,'near %.2f..%.2f far %.2f..%.2f  frame width %.2f..%.2f'%(R[:,0].min(),R[:,0].max(),R[:,1].min(),R[:,1].max(),w.min(),w.max()))
    np.save(S+'/zrange.npy',out); print(round(time.time()-t,1),'s')
