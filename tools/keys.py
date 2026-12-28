"""Correct geometry deltas (relative_key) and absolute-key weights, without replaying the timeline."""
import bpy,sys,os,json,time,numpy as np
argv=sys.argv[sys.argv.index('--')+1:]; out=argv[0]
edit=bpy.data.scenes['00   Bad Apple!!   •   v8']
strips=sorted([s for s in edit.sequence_editor.sequences_all if s.type=='SCENE'],key=lambda s:s.frame_final_start)
def co(x,n):
    v=np.empty(n*3,np.float32); x.foreach_get('co',v); return v
def absw(key,t):
    kb=key.key_blocks; n=len(kb); w=np.zeros(n,np.float32); fr=np.array([k.frame for k in kb])
    if t<=fr[0]: w[0]=1; return w
    if t>=fr[-1]: w[-1]=1; return w
    i=int(np.searchsorted(fr,t,side='right'))-1; d=(t-fr[i])/(fr[i+1]-fr[i])
    ip=kb[i].interpolation
    if ip=='KEY_LINEAR': T=(0,1-d,d,0)
    elif ip in('KEY_CARDINAL','KEY_CATMULL_ROM'):
        c=.71 if ip=='KEY_CARDINAL' else .5
        T=(-c*d**3+2*c*d*d-c*d,(2-c)*d**3+(c-3)*d*d+1,(c-2)*d**3+(3-2*c)*d*d+c*d,c*d**3-c*d*d)
    else: T=(-d**3/6+d*d/2-d/2+1/6,d**3/2-d*d+2/3,-d**3/2+d*d/2+d/2+1/6,d**3/6)
    for j,x in zip((i-1,i,i+1,i+2),T): w[min(n-1,max(0,j))]+=x
    return w
done=set()
for si in map(int,argv[1:]):
    st=strips[si]; s=st.scene; t0=time.time()
    z=np.load(f'{out}/s{si:02d}.npz',allow_pickle=False); obs=[s.objects[n] for n in z['names']]; keyed=z['keyed']; W=z['W'].copy(); frames=z['frames']
    kinds=set(); drv=0; c=0; cols=[]
    for i,k in keyed:
        key=obs[i].data.shape_keys; cols.append(c)
        if not key.use_relative:
            ad=key.animation_data; fc=None
            if ad and ad.action:
                fcs=list(ad.action.fcurves) if ad.action_slot is None else [f for l in ad.action.layers for sp in l.strips for f in sp.channelbag(ad.action_slot).fcurves]
                fc=next((f for f in fcs if f.data_path=='eval_time'),None)
            if ad and len(ad.drivers): drv+=1
            kinds|={b.interpolation for b in key.key_blocks}
            for fi,f in enumerate(frames): W[fi,c:c+k]=absw(key,fc.evaluate(f) if fc else key.eval_time)
        c+=k
    cam=s.camera.name; gp=f'{out}/key_{cam}.npz'
    if cam not in done:
        done.add(cam); g={}; seen={}
        for i,k in keyed:
            d=obs[i].data
            if d.name in seen: continue
            seen[d.name]=len(seen); n=len(d.vertices); kb=d.shape_keys.key_blocks
            A=np.stack([co(b.data,n) for b in kb]); idx={b.name:j for j,b in enumerate(kb)}
            if d.shape_keys.use_relative: D=A-A[[idx[b.relative_key.name] for b in kb]]; D[0]=0
            else: D=A-A[0]
            g[f'k{seen[d.name]}']=D; g[f'b{seen[d.name]}']=A[0]
        np.savez(gp,names=np.array(list(seen)),**g)
        G=g; N=seen
    # check against Blender's evaluated meshes, over spread frames
    err=0.; worst=''; bpy.context.window.scene=s
    for fi in np.linspace(8,len(frames)-1,5).astype(int):
        s.frame_set(int(frames[fi])); dg=bpy.context.evaluated_depsgraph_get()
        for (i,k),c in zip(keyed,cols):
            d=obs[i].data; q=N[d.name]; w=W[fi,c:c+k]
            p=G[f'b{q}']+w@G[f'k{q}']; e=co(obs[i].evaluated_get(dg).data.vertices,len(d.vertices)); r=float(np.abs(p-e).max())
            if r>err: err,worst=r,obs[i].name
    np.save(f'{out}/w{si:02d}.npy',W)
    print('K',si,st.name,'err %.2e'%err,worst if err>1e-4 else '',kinds,'drivers',drv,'sec',round(time.time()-t0,1),flush=True)
