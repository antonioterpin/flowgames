"""Keep the website and generated manuscript numbers current during experiments."""
import argparse,json,os,re,subprocess,time
from pathlib import Path
from art_collection import ROOT,SESSION,SITE,atomic_json
parser=argparse.ArgumentParser();parser.add_argument('--website-only',action='store_true');args=parser.parse_args()
paper=Path('/home/antonioterpin/paper-art-of-piv');python=SESSION.parent/'flowgym-pr70/.venv/bin/python'
page=SITE/'art-training.html';s=page.read_text()
s=s.replace('The original ROI initializations remained at chance. A further run uses PR #70’s optional 256 × 240 router input; the DIS inputs and library are unchanged.','The original ROI initializations and the smaller router-input trial remained at chance. The current retry uses the original native input and the approved learning rate 0.0001; the data, augmentation, and frozen library are unchanged.')
if 'ablationProgress' not in s:
    s=s.replace('<section><h2>Data and preprocessing</h2>','<section><h2>DIS augmentation ablation</h2><p id="ablationProgress">Loading…</p><p>Five paired seeds with augmentation and five without. Checkpoints are selected on validation; all are evaluated on the new test recordings. Full five-seed summaries appear when complete.</p><div id="ablationResults"></div></section><section><h2>Self-supervised validation</h2><p id="selfProgress">Loading…</p><p>All 3,598 DIS validation pairs. Particle-rich support is shared across native, 64×64, and 16×16 flow grids. Local correlation after image warping and discrepancy from a slow DIS reference are complementary diagnostics; neither is ground-truth velocity error.</p><div id="selfResults"></div></section><section><h2>Data and preprocessing</h2>')
    s=s.replace('</script></html>',r'''async function paperProgress(){try{const p=await(await fetch('art-paper-progress.json?'+Date.now())).json();document.getElementById('ablationProgress').textContent=p.jobs.map(j=>j.variant.replaceAll('_',' ')+' seed '+j.seed+': '+j.state+(j.steps!==undefined?' ('+j.steps+'/3000)':'')).join(' · ');document.getElementById('selfProgress').textContent=p.self_supervised.state+' · '+p.self_supervised.completed+'/'+p.self_supervised.total+' pairs';const r=await(await fetch('art-paper-results.json?'+Date.now())).json();document.getElementById('ablationResults').innerHTML='<table><tr><th>Variant</th><th>Seed</th><th>Test label agreement</th></tr>'+r.augmentation_runs.map(x=>'<tr><td>'+x.variant.replaceAll('_',' ')+'</td><td>'+x.seed+'</td><td>'+(100*x.test_accuracy).toFixed(2)+'%</td></tr>').join('')+'</table>';if(r.self_supervised.complete){let html='';for(const metric of ['reference_epe_px','warped_local_ncc']){html+='<h3>'+(metric==='reference_epe_px'?'Discrepancy from R12 (px; lower is better)':'Local warped correlation (higher is better)')+'</h3><table><tr><th>Setting</th><th>Model</th><th>Native</th><th>64×64</th><th>16×16</th></tr>';for(const setting of ['A','B'])for(const model of ['A','B','Fixed',...(metric==='warped_local_ncc'?['R12','Zero']:[])]){html+='<tr><td>'+setting+'</td><td>'+model+'</td>'+['native','64','16'].map(scale=>'<td>'+r.self_supervised.rows.find(x=>x.setting===setting&&x.model===model&&x.scale===scale&&x.metric===metric).value.toFixed(4)+'</td>').join('')+'</tr>';}html+='</table>';}document.getElementById('selfResults').innerHTML=html;}}catch(e){}}paperProgress();setInterval(paperProgress,10000);</script></html>''')
if not args.website_only:page.write_text(s)
while True:
    ablation=json.loads((SITE/'art-dis-ablation.json').read_text());jobs=ablation['jobs']
    for j in jobs:
        if j.get('log') and Path(j['log']).exists():
            text=Path(j['log']).read_text(errors='replace');steps=re.findall(r'Batch (\d+) finished',text)
            if steps:j['steps']=int(steps[-1])+1
            if 'Final validation (step 3000)' in text:j['steps']=3000
    ss=json.loads((SITE/'art-dis-self-supervised.json').read_text())
    atomic_json(SITE/'art-paper-progress.json',dict(jobs=jobs,self_supervised=ss,updated_unix=time.time()))
    if args.website_only:
        result_path=SITE/'art-paper-results.json'
        results=json.loads(result_path.read_text()) if result_path.exists() else {}
        by_run={(r['variant'],r['seed']):r for r in results.get('augmentation_runs',[])}
        for job in jobs:
            result=SESSION/'dis_augmentation_ablation'/f"{job['variant']}_seed{job['seed']}_results.json"
            if job['state']=='complete' and result.exists():
                record=json.loads(result.read_text());correct,total=record['counts']['test']
                by_run[job['variant'],job['seed']]=dict(variant=job['variant'],seed=job['seed'],test_accuracy=correct/total,checkpoint_step=record['checkpoint_step'])
        results['augmentation_runs']=sorted(by_run.values(),key=lambda r:(r['variant'],r['seed']))
        results['augmentation_complete']=len(by_run)==10
        atomic_json(result_path,results)
    else:
        with (SESSION/'logs/paper_results_publisher.log').open('a') as log:
            code=subprocess.run([str(python),str(paper/'scripts/collect_pinball_results.py'),'--summary-json',str(SITE/'art-paper-results.json')],cwd=paper,stdout=log,stderr=subprocess.STDOUT).returncode
        if code:print('Paper collector returned',code,flush=True)
    if all(j['state'] in ('complete','error') for j in jobs) and ss['state']=='complete':break
    time.sleep(20)
