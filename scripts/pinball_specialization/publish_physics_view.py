"""Put recorded fields and directly inspectable particle motion before audit tables."""
from pathlib import Path
from common import SITE
p=SITE/'index.html';s=p.read_text()
if 'id="particleEvidence"' in s:raise SystemExit('Physics panel already present')
quality_start=s.index('<section><h2>Particle-supported EPE')
physics_start=s.index('<section><h2>Physical interpretation')
figure_start=s.index('<div id="fieldComparison"')
repro_start=s.index('<section><h2>Reproducibility')
quality=s[quality_start:physics_start];physics=s[physics_start:figure_start];figures=s[figure_start:repro_start]
particle='''<section id="particleEvidence"><h2>Look at the particle motion</h2><p>These are recorded image pairs separated by 2.5 ms, with intensity capping and no Gaussian blur. Cyan is frame 1; magenta is frame 2; overlapping image signal appears white. The prediction panels show frame 2: grey crosses mark first-frame particle features, and colored rings mark where each estimator predicts they will move.</p><p>Arrow lengths are actual predicted displacements, enlarged with the image. Look for rings landing on the same bright particles in frame 2. This is a direct visual check, not a ground-truth annotation.</p><div class="toolbar"><label>Example <select id="particleSelect"></select></label><button id="blinkPair">Blink the recorded pair</button></div><p id="particleSelection"></p><div id="particleViews" class="particle-grid"></div><details><summary>Numerical check: change only A's search iterations</summary><p>A6 below keeps A's patch size, stride, input, and initialization, and increases its search from 2 to 6 iterations. It is a convergence diagnostic, separate from the budgeted A/B selection. In the counter example, the longer search moves its endpoints toward B and the observed particles.</p><div class="particle-grid"><div><h3>A with 6 iterations</h3><img id="iterationCheck" alt="A with only its iteration count increased to six"></div><div><h3>Location in the full cropped image</h3><img id="particleContext" alt="Selected region outlined on the estimator input"></div></div></details></section>'''
s=s[:quality_start]+figures+particle+physics+'<details id="metricEvidence"><summary>Numerical audits, reference EPE, and matched-budget timing</summary>'+quality+'</details>'+s[repro_start:]
s=s.replace('</style>', '.particle-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.particle-grid img{width:100%;image-rendering:pixelated;border:1px solid var(--line);cursor:zoom-in}.particle-grid h3{font-size:15px}#metricEvidence>summary{padding:18px;cursor:pointer;background:var(--panel);border:1px solid var(--line);border-radius:8px}@media(max-width:850px){.particle-grid{grid-template-columns:1fr}} </style>')
s=s.replace("e.target.matches('.row img,.roi img')", "e.target.matches('.row img,.roi img,.particle-grid img')")
script='''
let motionData=null,blinkTimer=null,blinkSecond=false;
function stopBlink(){if(blinkTimer)clearInterval(blinkTimer);blinkTimer=null;blinkSecond=false;$('#blinkPair').textContent='Blink the recorded pair';}
function showMotion(){if(!motionData)return;stopBlink();const e=motionData.examples[Number($('#particleSelect').value)||0];$('#particleSelection').textContent=e.selection_note+' Example at '+e.time_s.toFixed(2)+' s; 96×96 source pixels enlarged 6×.';$('#particleViews').innerHTML=[['Frame 1','first'],['Frame 2 · +2.5 ms','second'],['Both frames · cyan / magenta','overlay'],['DIS A predicted endpoints','A'],['DIS B predicted endpoints','B'],['Fixed C predicted endpoints','C']].map(([label,key])=>`<div><h3>${label}</h3><img ${key==='first'?'id="blinkImage"':''} src="${e.prefix}_${key}.png" alt="${label} in ${e.label}"></div>`).join('');$('#iterationCheck').src=e.prefix+'_A6.png';$('#particleContext').src=e.prefix+'_context.jpg';}
$('#particleSelect').onchange=showMotion;$('#blinkPair').onclick=()=>{if(blinkTimer){stopBlink();showMotion();return;}$('#blinkPair').textContent='Stop blinking';const e=motionData.examples[Number($('#particleSelect').value)||0];blinkTimer=setInterval(()=>{blinkSecond=!blinkSecond;$('#blinkImage').src=e.prefix+'_'+(blinkSecond?'second':'first')+'.png';},450);};
async function loadMotion(){try{const d=await(await fetch('particle_motion.json?t='+Date.now())).json();if(JSON.stringify(d)===JSON.stringify(motionData))return;motionData=d;$('#particleSelect').innerHTML=d.examples.map((e,i)=>`<option value="${i}">${esc(e.label)} · ${e.selection==='disagreement'?'large A/B difference':'central window'}</option>`).join('');showMotion();}catch(e){console.warn(e);}}
loadMotion();setInterval(loadMotion,10000);
'''
s=s.replace('</script></html>',script+'\n</script></html>');p.write_text(s)
print('Fields and particle-motion evidence published before numerical audit tables')
