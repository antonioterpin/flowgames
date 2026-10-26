"""Publish held-out label accuracy and recording timelines on the lab website."""
import json
import shutil
from pathlib import Path
from art_collection import SESSION,SITE,atomic_json

results=json.loads((SESSION/'results.json').read_text())
for case in ('dis','roi'):
    shutil.copy2(SESSION/case/'validation_predictions.json',SITE/f'art-{case}-predictions.json')
atomic_json(SITE/'art-training-results.json',results)
page=SITE/'art-training.html'
s=page.read_text()
if 'validationTimelines' not in s:
    s=s.replace('<section id="results" hidden>', '<section id="validationTimelines" hidden><h2>Predictions throughout each validation recording</h2><p>Every held-out pair is shown in acquisition order. Colors indicate the predicted library member; the label comes from the frozen motor setting. These recordings also selected the checkpoints.</p><div id="timelines"></div></section><section id="results" hidden>')
    s=s.replace('</script></html>', '''
const palette=['#78e2bb','#e9a0ea','#ffa653'];
async function timelines(){try{const results=await(await fetch('art-training-results.json')).json();const host=document.getElementById('timelines');host.replaceChildren();for(const [name,result] of Object.entries(results)){const title=document.createElement('h3');title.textContent=name.toUpperCase()+' · confusion matrix (rows: label; columns: prediction)';host.appendChild(title);const matrix=document.createElement('pre');matrix.textContent=result.confusion_matrix.map((r,i)=>i+' | '+r.map(n=>String(n).padStart(5)).join(' ')).join('\\n');host.appendChild(matrix);const rows=await(await fetch('art-'+name+'-predictions.json')).json();const groups={};for(const r of rows)(groups[r.recording]??=[]).push(r);for(const [record,items] of Object.entries(groups)){const label=document.createElement('p');label.textContent=record+' · label '+items[0].label+' · '+(100*items.filter(r=>r.label===r.prediction).length/items.length).toFixed(2)+'% agreement';host.appendChild(label);const canvas=document.createElement('canvas');canvas.width=items.length;canvas.height=32;canvas.style.width='100%';canvas.style.height='32px';const ctx=canvas.getContext('2d');items.forEach((r,i)=>{ctx.fillStyle=palette[r.prediction];ctx.fillRect(i,0,1,32)});host.appendChild(canvas);const legend=document.createElement('p');legend.className='muted';legend.textContent='Start of 60-second recording → end. Member 0: green; member 1: purple; member 2: orange.';host.appendChild(legend)}}document.getElementById('validationTimelines').hidden=false;}catch(e){console.log(e)}}timelines();
</script></html>''')
    page.write_text(s)
print('http://100.93.224.45:8766/art-training.html')
