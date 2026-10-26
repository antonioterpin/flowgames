"""Prepare recorded short-pulse image pairs and independent tracks; no estimator scoring."""
import argparse,json
import numpy as np
from common import OUT,preprocess,short_pair_indices,get_cache_dir,preprocessing_signature
from reference import reference,particle_tracks
p=argparse.ArgumentParser();p.add_argument('--captures',required=True);p.add_argument('--pairs',type=int,default=24);args=p.parse_args();cache=get_cache_dir('offline_cache');cache.mkdir(exist_ok=True)
for cap in args.captures.split(','):
 path=cache/f'{cap}_{args.pairs}.npz'
 if path.exists():print('EXISTS',cap,flush=True);continue
 d=np.load(OUT/'captures'/f'{cap}.npz');assert d['command_rpm'][3:].tolist()==[-200,200]
 eligible,pairing=short_pair_indices(d);frames=d['frames'];inds=eligible[np.linspace(0,len(eligible)-1,args.pairs,dtype=int)];payload={};meta=dict(pairing=pairing,rpm=d['command_rpm'].tolist(),indices=inds.tolist())
 for k,idx in enumerate(inds):
  a,b=[preprocess(x) for x in frames[idx:idx+2]];xy,ref,q=reference(a,b);px,pt=particle_tracks(a,b)
  for key,val in dict(a=a,b=b,xy=xy,ref=ref,px=px,pt=pt).items():payload[f'{k}_{key}']=val
 payload['meta']=np.array(json.dumps(meta));np.savez_compressed(path,**payload);print('PREPARED',cap,meta,flush=True)
