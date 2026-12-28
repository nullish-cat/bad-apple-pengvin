"""Bake one strip of the v8 master: rigid tracks, shape-key weights, cameras, post values."""
import bpy,sys,os,json,time,numpy as np
argv=sys.argv[sys.argv.index('--')+1:]
out=argv[0]; PAD=8
edit=bpy.data.scenes['00   Bad Apple!!   •   v8']
strips=sorted([s for s in edit.sequence_editor.sequences_all if s.type=='SCENE'],key=lambda s:s.frame_final_start)
def verts(d):
    v=np.empty(len(d.vertices)*3,np.float32); d.vertices.foreach_get('co',v); return v.reshape(-1,3)
for si in map(int,argv[1:]):
    st=strips[si]; s=st.scene; bpy.context.window.scene=s; t0=time.time()
    a,b=st.frame_final_start,st.frame_final_end-1
    obs=[o for o in s.objects if o.type=='MESH' and not o.hide_render and len(o.data.vertices) and len(o.data.loop_triangles)]
    post=next(o for o in s.objects if 'split' in o.keys() and 'blur' in o.keys())
    mark=next((o for o in s.objects if 'Light wave • front' in o.name),None)
    tones=[int(255*max(0,min(1,o.active_material.diffuse_color[0]))+.5) if o.active_material else 0 for o in obs]
    keyed=[(i,o) for i,o in enumerate(obs) if o.data.shape_keys]
    ks=[(i,o,len(o.data.shape_keys.key_blocks)) for i,o in keyed]
    flags=set()
    for i,o in keyed:
        k=o.data.shape_keys
        if not k.use_relative: flags.add('absolute')
        for kb in k.key_blocks:
            if kb.vertex_group: flags.add('vgroup')
            if kb.mute: flags.add('mute')
            if kb.relative_key!=k.reference_key: flags.add('relkey')
        if o.show_only_shape_key: flags.add('solo')
    frames=np.arange(a-PAD,b+1); F=len(frames)
    M=np.empty((F,len(obs),16),np.float32); W=np.zeros((F,sum(k for *_,k in ks)),np.float32)
    cam=np.empty((F,16),np.float64); cp=np.empty((F,8),np.float32); pv=np.zeros((F,5),np.float32); mk=np.zeros((F,3),np.float32)
    err=0.; checks=set(np.linspace(PAD,F-1,4).astype(int).tolist())
    for fi,f in enumerate(frames):
        s.frame_set(int(f)); dg=bpy.context.evaluated_depsgraph_get()
        ev=[o.evaluated_get(dg) for o in obs]
        M[fi]=np.array([e.matrix_world for e in ev],np.float32).reshape(-1,16)
        c=0
        for i,o,k in ks:
            kv=ev[i].data.shape_keys or o.data.shape_keys
            ek=o.data.shape_keys.evaluated_get(dg).key_blocks
            buf=np.empty(k,np.float32); ek.foreach_get('value',buf); W[fi,c:c+k]=buf; c+=k
        ce=s.camera.evaluated_get(dg); cd=ce.data
        cam[fi]=np.array(ce.matrix_world).reshape(16)
        cp[fi]=[cd.type=='PERSP',cd.ortho_scale,cd.lens,cd.sensor_height if cd.sensor_fit=='VERTICAL' else -cd.sensor_width,cd.shift_x,cd.shift_y,cd.clip_start,cd.clip_end]
        pe=post.evaluated_get(dg)
        pv[fi]=[pe['split'],pe['background'],pe['glow'],pe['blur'],pe['diagonal'] if 'diagonal' in pe.keys() else -9]
        if mark: mk[fi]=mark.evaluated_get(dg).matrix_world.translation
        if fi in checks:
            c=0
            for i,o,k in ks:
                kb=o.data.shape_keys.key_blocks; w=W[fi,c:c+k]; c+=k
                e=verts(ev[i].data)
                r=np.empty(len(e)*3,np.float32); kb[0].data.foreach_get('co',r); r=r.reshape(-1,3); p=r.copy()
                for j in range(1,k):
                    if abs(w[j])>1e-7 and not kb[j].mute:
                        q=np.empty(r.size,np.float32); kb[j].data.foreach_get('co',q); p+=w[j]*(q.reshape(-1,3)-r)
                err=max(err,float(np.abs(p-e).max()))
    np.savez(f'{out}/s{si:02d}.npz',frames=frames,M=M,W=W,cam=cam,cp=cp,pv=pv,mk=mk,tones=np.array(tones),names=np.array([o.name for o in obs]),
        mesh=np.array([o.data.name for o in obs]),keyed=np.array([[i,k] for i,_,k in ks]).reshape(-1,2),strip=json.dumps(dict(name=st.name,scene=s.name,first=a,last=b,exposure=s.get('exposure_table'),chapter=s.get('chapter'),mark=bool(mark))))
    # geometry, one file per scene family
    fam=s['exposure_table'].replace('/','_') if '14' not in s.camera.name else 'closing'
    gp=f'{out}/geo_{s.camera.name}.npz'
    if not os.path.exists(gp):
        g={}; names=[]
        for o in {o.data.name:o for o in obs}.values():
            d=o.data; n=len(names); names.append(d.name)
            tr=np.empty(len(d.loop_triangles)*3,np.int32); d.loop_triangles.foreach_get('vertices',tr); g[f't{n}']=tr
            if d.shape_keys:
                kb=d.shape_keys.key_blocks; r=np.empty(len(d.vertices)*3,np.float32); kb[0].data.foreach_get('co',r); g[f'v{n}']=r
                D=np.empty((len(kb),r.size),np.float32)
                for j,kk in enumerate(kb): kk.data.foreach_get('co',D[j])
                g[f'k{n}']=D-r
            else: g[f'v{n}']=verts(d).reshape(-1)
        tp=f'{gp}.{os.getpid()}.npz'; np.savez(tp,names=np.array(names),**g); os.replace(tp,gp)
    print('B',si,st.name,F,'objs',len(obs),'flags',flags,'keyerr %.2e'%err,'sec',round(time.time()-t0,1),flush=True)
