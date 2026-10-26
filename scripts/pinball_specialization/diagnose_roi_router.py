"""Inspect input sensitivity and layer activations without training or using test data."""
import csv,json,sys
from pathlib import Path
import jax,jax.numpy as jnp,numpy as np,scipy.io
from flax.traverse_util import flatten_dict
from flowgym.make import make_estimator
from flowgym.utils import load_configuration
S=Path('/home/antonioterpin/flowgames/results/pinball_specialization/art_training/session_20261025T2358Z')
R=S.parent/'flowgym-pr70'
rows=list(csv.DictReader((S/'roi/pairs.csv').open()))
pairs=[];labels=[]
for label in range(3):
    chosen=[(i,r) for i,r in enumerate(rows) if r['split']=='train' and int(r['label'])==label][::900][:2]
    for i,r in chosen:
        z=scipy.io.loadmat(S/'roi/dataset/train'/f"{i:06d}_{Path(r['frame1']).stem}.mat")
        pairs.append(np.stack([z['I0'],z['I1']],-1));labels.append(label)
x=jnp.asarray(np.stack(pairs));labels=jnp.asarray(labels)
for variant in ('pinball_roi_labels','pinball_roi_labels_seed1','pinball_roi_labels_downsample'):
    cfg=load_configuration(str(R/'experiments'/variant/'models/router.yaml'))
    paths=sorted((R/'experiments'/variant/'runs').glob('**/checkpoints/*/_CHECKPOINT_METADATA'),key=lambda p:int(p.parent.name))
    for path in (paths[0],paths[-1]):
        state,_,_,model=make_estimator(estimator_config=cfg,image_shape=(1,720,768),load_from=str(path.parent),rng=jax.random.PRNGKey(0))
        xx=x if 'downsample' not in variant else jax.image.resize(x,(len(labels),240,256,2),method='bilinear')
        output,intermediate=model.model.apply({'params':state.params},xx,capture_intermediates=True,mutable=['intermediates'])
        summary=[]
        for key,value in flatten_dict(intermediate['intermediates']).items():
            if key[-1]=='__call__' and (key[0]=='encoder' or len(key)==1):
                a=np.asarray(value[0]);summary.append(dict(layer='/'.join(key),shape=list(a.shape),mean=float(a.mean()),std=float(a.std()),zero_fraction=float(np.mean(a==0)),across_examples=float(np.std(a,axis=0).mean())))
        def loss(p):
            logits=model.model.apply({'params':p},xx)
            return -jax.nn.log_softmax(logits)[jnp.arange(len(labels)),labels].mean()
        gradients=jax.jit(jax.grad(loss))(state.params)
        stats={ '/'.join(k):dict(norm=float(jnp.linalg.norm(v)),zero_fraction=float(jnp.mean(v==0))) for k,v in flatten_dict(gradients).items() if k[0]=='encoder'}
        report=dict(variant=variant,step=int(path.parent.name),logits=np.asarray(output).tolist(),layers=summary,gradients=stats)
        print(json.dumps(report),flush=True)
