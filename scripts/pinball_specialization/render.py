"""Export paired magnitude/curl timelines at full, 16², and 64² resolution."""
import argparse
import json
import time
import yaml
import cv2
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from reference import reference
from common import OUT,SITE,CANDIDATES,make_dis,preprocess,image_mask,residual,coarse,save_json,short_pair_indices

p=argparse.ArgumentParser()
p.add_argument('--trial',default='initial')
p.add_argument('--include',default='')
p.add_argument('--a',default='fine_9')
p.add_argument('--b',default='coarse_9')
p.add_argument('--budget',type=float,default=10)
p.add_argument('--output',default='report.json')
p.add_argument('--finding',default='Exploratory results. Complementary quality across flow regimes has not yet been established.')
args=p.parse_args()
working_crop=yaml.safe_load((OUT/'preprocessing.yaml').read_text())['preprocessing_steps'][0]
working_height=working_crop['target_height'];working_width=working_crop['target_width']
chosen={'A':args.a,'B':args.b}
models={key:make_dis(CANDIDATES[name]) for key,name in chosen.items()}
fields={};images={};metadata=[];mags=[];curls=[];scores=[]
paths=sorted((OUT/'captures').glob(f'{args.trial}_*.npz'))
if args.include:
    order=args.include.split(',');paths=sorted([p for p in paths if p.stem in order],key=lambda p:order.index(p.stem))
for path in paths:
    if args.include and path.stem not in args.include.split(','):continue
    data=np.load(path);frames=data['frames'];ids=data['block_ids']
    eligible,pairing=short_pair_indices(data)
    indices=eligible[np.linspace(0,len(eligible)-1,5,dtype=int)]
    print('RENDER',path.stem,flush=True)
    asset_name=f'{path.stem}__{args.a}__{args.b}__h{working_height}'
    measured=[];prep_times=[];transfer_times=[]
    for i,idx in enumerate(indices):
        tick=time.perf_counter();a=preprocess(frames[idx]);b=preprocess(frames[idx+1]);prep_times.append((time.perf_counter()-tick)*1000)
        images[path.stem,i]=a
        ja,jb=jnp.asarray(a),jnp.asarray(b);ja.block_until_ready();jb.block_until_ready()
        cv2.imwrite(str(SITE/f'{asset_name}_raw_{i}.jpg'),np.flipud(a).astype(np.uint8))
        mask=image_mask(a,b)
        xy,ref,quality=reference(a,b)
        for label,model in models.items():
            for _ in range(3): model(ja,jb).block_until_ready()
            times=[]
            for _ in range(10):
                tick=time.perf_counter();f=model(ja,jb);f.block_until_ready();times.append((time.perf_counter()-tick)*1000)
            tick=time.perf_counter();flow=np.asarray(f);transfer_times.append((time.perf_counter()-tick)*1000)
            fields[path.stem,label,i]=flow
            mags.append(np.linalg.norm(flow,axis=-1)[80:-24:4,24:-24:4].ravel())
            curl=np.gradient(flow[...,1],axis=1,edge_order=2)-np.gradient(flow[...,0],axis=0,edge_order=2)
            curls.append(np.abs(curl[80:-24:4,24:-24:4]).ravel())
            row={'label':label,'times':times,'ncc':residual(a,b,flow,mask)['ncc'],
                 'displacement':float(np.median(np.linalg.norm(flow,axis=-1)[mask]))}
            row['reference_epe_full']=float(np.mean(np.linalg.norm(flow[xy[:,1],xy[:,0]]-ref,axis=-1)))
            row['reference_windows']=len(xy)
            for n in (16,64):
                cf=coarse(flow,n);up=cv2.resize(cf,(flow.shape[1],flow.shape[0]),interpolation=cv2.INTER_LINEAR)
                row[f'ncc_{n}']=residual(a,b,up,mask)['ncc']
                row[f'reference_epe_{n}']=float(np.mean(np.linalg.norm(up[xy[:,1],xy[:,0]]-ref,axis=-1)))
            measured.append(row)
    for label in models:
        rows=[r for r in measured if r['label']==label];times=sum([r['times'] for r in rows],[])
        scores.append(dict(regime=path.stem,estimator=label,p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
            **{k:float(np.mean([r[k] for r in rows])) for k in ('ncc','ncc_16','ncc_64','displacement','reference_epe_full','reference_epe_16','reference_epe_64','reference_windows')}))
    differences={}
    for n in (16,64):
        differences[str(n)]=float(np.mean([np.linalg.norm(coarse(fields[path.stem,'A',i],n)-coarse(fields[path.stem,'B',i],n),axis=-1).mean() for i in range(5)]))
    rpms=data['command_rpm'][:3].tolist()
    metadata.append(dict(pairing=pairing,name=path.stem,asset_name=asset_name,label=path.stem.replace('_',' ').title(),trial=path.stem.rsplit('_',1)[0],rpm=rpms,propeller_rpm=data['command_rpm'][3:].tolist(),sine_frequency_hz=float(data['sine_frequency_hz']) if 'sine_frequency_hz' in data else 0,sine_amplitude_rpm=data['sine_amplitude_rpm'].tolist() if 'sine_amplitude_rpm' in data else [0,0,0],
       pairs=[int(ids[x]) for x in indices],note='short-pulse phase · 2.5 ms illumination interval',
       summary=f"A/B vector disagreement: {differences['16']:.3f} px/pair at 16×16; {differences['64']:.3f} at 64×64. This alone does not establish accuracy.",
       disagreement=differences,preprocessing_pair_median_ms=float(np.median(prep_times)),device_to_host_median_ms=float(np.median(transfer_times)),
       measured_rpm=data['measured_rpm'].tolist()))
limit=max(1,float(np.ceil(np.percentile(np.concatenate(mags),99))))
curl_limit=max(.05,float(np.ceil(np.percentile(np.concatenate(curls),99)*20)/20))
print('SCALES',limit,curl_limit,flush=True)
for item in metadata:
    name=item['name']
    asset_name=item['asset_name']
    payload={f'{label}_{i}':fields[name,label,i] for label in models for i in range(5)}
    np.savez_compressed(OUT/f'{asset_name}_selected_fields.npz',**payload)
    for label in models:
        for i in range(5):
            f=fields[name,label,i]
            for resolution in ('full','16','64'):
                g=f if resolution=='full' else coarse(f,int(resolution))
                spacing=(f.shape[0]/g.shape[0],f.shape[1]/g.shape[1])
                curl=np.gradient(g[...,1],spacing[1],axis=1,edge_order=2)-np.gradient(g[...,0],spacing[0],axis=0,edge_order=2)
                magnitude=np.linalg.norm(g,axis=-1)
                for quantity,array,cmap,vmin,vmax in [('magnitude',magnitude,'turbo',0,limit),('vorticity',curl,'RdBu_r',-curl_limit,curl_limit)]:
                    rgb=(plt.get_cmap(cmap)(np.clip((np.flipud(array)-vmin)/(vmax-vmin),0,1))[...,:3]*255).astype(np.uint8)
                    rgb=cv2.resize(rgb,(working_width,working_height),interpolation=cv2.INTER_NEAREST)
                    if quantity=='magnitude':
                        small=coarse(f,16 if resolution=='16' else 24)
                        small=np.flipud(small).copy();small[...,1]*=-1
                        for y in range(small.shape[0]):
                            for x in range(small.shape[1]):
                                u,v=small[y,x];mag=np.hypot(u,v)
                                if mag<.12:continue
                                cx=int((x+.5)*working_width/small.shape[1]);cy=int((y+.5)*working_height/small.shape[0]);length=14
                                start=(int(cx-u/mag*length/2),int(cy-v/mag*length/2));end=(int(cx+u/mag*length/2),int(cy+v/mag*length/2))
                                cv2.arrowedLine(rgb,start,end,(245,245,245),1,cv2.LINE_AA,tipLength=.35)
                    cv2.imwrite(str(SITE/f'{asset_name}_{label}_{resolution}_{quantity}_{i}.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
    for i in range(5):
        for resolution in ('full','16','64'):
            fa=fields[name,'A',i];fb=fields[name,'B',i]
            if resolution!='full': fa=coarse(fa,int(resolution));fb=coarse(fb,int(resolution))
            d=np.linalg.norm(fa-fb,axis=-1)
            rgb=(plt.get_cmap('turbo')(np.clip(np.flipud(d)/limit,0,1))[...,:3]*255).astype(np.uint8)
            rgb=cv2.resize(rgb,(working_width,working_height),interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(SITE/f'{asset_name}_difference_{resolution}_{i}.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
for name,cmap,vmin,vmax in [('magnitude','turbo',0,limit),('vorticity','RdBu_r',-curl_limit,curl_limit)]:
    fig,ax=plt.subplots(figsize=(4,.6));fig.patch.set_facecolor('#10171b')
    fig.subplots_adjust(bottom=.5,top=.95,left=.08,right=.92)
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(vmin,vmax),cmap=cmap),cax=ax,orientation='horizontal')
    cb.ax.tick_params(colors='#edf3f1',labelsize=9);fig.savefig(SITE/f'{args.trial}__{args.a}__{args.b}_{name}_legend.png',dpi=140,facecolor=fig.get_facecolor());plt.close(fig)
report=dict(working_shape=[working_height,working_width],preprocessing=yaml.safe_load((OUT/'preprocessing.yaml').read_text()),legend_prefix=f'{args.trial}__{args.a}__{args.b}_',updated_unix=time.time(),budget_ms=args.budget,finding=args.finding,
    estimators={k:dict(name=v,**CANDIDATES[v],implementation='FlowGym JAX DIS',level_steps=1,var_refine_iters=0,temporal_propagation=False) for k,v in chosen.items()},
    regimes=metadata,scores=scores,scales=dict(magnitude_px_per_pair=limit,curl_per_pair=curl_limit),
    method='Cylinder IDs: 5 front, 4 rear left, 3 rear right. Propellers fixed at ID 8=−200 RPM and ID 20=+200 RPM. Camera geometry and illumination are fixed. Each field uses the same 1024×640 shared crop (wall strip removed) and independently verified short-illumination pair (BlockID parity is checked per recording) (2.5 ms configured illumination separation; frame-start spacing is 16.669 ms). Native, 16×16, and 64×64 fields preserve source-pixel displacement units; reduced grids use bilinear center sampling as in the paper. Curl is differentiated at each displayed grid with its physical pixel spacing. Images are reflected vertically; red curl is counterclockwise in that view. Timing is synchronized GPU estimator-only latency after warmup, excluding common preprocessing, transfers, and any selector. Raw NCC excludes a 24-pixel border; the former top-wall strip is removed before estimation. No trained ART selector or ground-truth accuracy claim is made.')
save_json(SITE/args.output,report)
print('REPORT READY',flush=True)
