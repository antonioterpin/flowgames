"""Pairwise ART inference with independent geometry for the selected member.

The PR's shared-history dispatcher assumes all member images have the parent
geometry. This adapter initializes the chosen member on its own processed
previous frame, which also supports the three frozen 256x256 ROI members.
Input: full-size camera-corrected uint8/float images. Camera warp occurs upstream.
"""
from __future__ import annotations
from pathlib import Path
import json
import jax
import jax.numpy as jnp
from flowgym.common.preprocess import build_preprocessing_steps
from flowgym.make import make_estimator
from flowgym.utils import load_configuration
from flowgym.utils import deep_merge
import goggles as gg

SESSION = Path(__file__).resolve().parents[2] / 'results/pinball_specialization/art_training/session_20261025T2358Z'
REPO = SESSION.parent / 'flowgym-pr70'


def load_model_config(path):
    """Resolve PR70's repository-relative inheritance from any launch cwd."""
    path = Path(path)
    if not path.is_absolute():
        path = REPO / path
    cfg = dict(gg.load_configuration(str(path)))
    parent = cfg.pop('extends', None)
    return gg.PrettyConfig(deep_merge(load_model_config(parent), cfg) if parent else cfg)


def make_pair_estimator(case: str):
    """Return a jitted camera-corrected-pair -> flow/logits/choice function."""
    if case not in ('dis','roi'):
        raise ValueError('case must be dis or roi')
    results=json.loads((SESSION/case/'validation_results.json').read_text())
    cfg=load_model_config(results.get('selected_model_config',str(REPO/'experiments'/f'pinball_{case}_labels/models/router.yaml')))
    trained,_,_,router=make_estimator(estimator_config=cfg,image_shape=(1,720,768),
                                    load_from=results['checkpoint'],rng=jax.random.PRNGKey(0))
    common=build_preprocessing_steps(load_configuration(str(SESSION/'deployment_preprocessing.yaml'))['preprocessing_steps'])
    library=load_configuration(str(REPO/'experiments'/f'pinball_{case}_labels/library.yaml'))
    shape=(1,720,768,2) if case=='dis' else (1,256,256,2)
    branches=[]
    for member in library['estimators']:
        member_cfg=load_model_config(member)
        weights,create,compute,_=make_estimator(estimator_config=member_cfg,image_shape=(1,720,768),estimate_shape=shape,rng=jax.random.PRNGKey(0))
        def run(pair, weights=weights, create=create, compute=compute):
            a,b=pair
            history=create(a,jax.random.PRNGKey(0))
            history,_=compute(b,history,weights)
            return history['estimates'][:,-1]
        branches.append(run)

    @jax.jit
    def infer(first,second):
        a,b=jnp.asarray(first,jnp.float32)[None],jnp.asarray(second,jnp.float32)[None]
        for transform in common:
            a,b=transform(a),transform(b)
        logits=router.q_estimate(a,b,trained)
        choice=jnp.argmax(logits[0]).astype(jnp.int32)
        flow=jax.lax.switch(choice,branches,(a,b))
        return dict(flow=flow[0],logits=logits[0],choice=choice)
    return infer
