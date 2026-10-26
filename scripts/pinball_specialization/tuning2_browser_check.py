"""Local Chromium DevTools smoke check using only Python's standard library."""
import base64
import hashlib
import json
import os
import socket
import struct
import time
import urllib.request
from pathlib import Path

page=json.load(urllib.request.urlopen('http://127.0.0.1:9225/json'))[0]
url=page['webSocketDebuggerUrl'];path=url.split('9225',1)[1]
sock=socket.create_connection(('127.0.0.1',9225),timeout=30)
key=base64.b64encode(os.urandom(16)).decode()
sock.sendall((f'GET {path} HTTP/1.1\r\nHost: 127.0.0.1:9225\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\nOrigin: http://127.0.0.1:9225\r\n\r\n').encode())
headers=b''
while b'\r\n\r\n' not in headers:headers+=sock.recv(1)
assert headers.startswith(b'HTTP/1.1 101 '),headers
counter=0

def receive(n):
    result=b''
    while len(result)<n:
        chunk=sock.recv(n-len(result))
        if not chunk:raise EOFError
        result+=chunk
    return result

def call(method,params=None):
    global counter
    counter+=1
    body=json.dumps(dict(id=counter,method=method,params=params or {})).encode();mask=os.urandom(4)
    header=bytes([0x81,0x80|len(body)]) if len(body)<126 else bytes([0x81,0x80|126])+struct.pack('!H',len(body))
    sock.sendall(header+mask+bytes(b^mask[i%4] for i,b in enumerate(body)))
    fragments=b''
    while True:
        first,second=receive(2);length=second&127
        if length==126:length=struct.unpack('!H',receive(2))[0]
        elif length==127:length=struct.unpack('!Q',receive(8))[0]
        payload=receive(length)
        fragments+=payload
        if not first&128:continue
        message=json.loads(fragments);fragments=b''
        if message.get('id')==counter:
            if 'error' in message:raise RuntimeError(message)
            return message['result']

def js(expression):
    result=call('Runtime.evaluate',dict(expression=expression,returnByValue=True,awaitPromise=True))
    if 'exceptionDetails' in result:raise RuntimeError(result)
    return result['result'].get('value')

call('Page.navigate',dict(url='http://100.93.224.45:8766/tuning2.html'))
call('Emulation.setDeviceMetricsOverride',dict(width=1500,height=1400,deviceScaleFactor=1,mobile=False))
js('new Promise(r=>setTimeout(r,2500))')
assert js('report.regimes.length')==7
for grid,quantity in [('full','vorticity'),('64','magnitude'),('16','magnitude')]:
 js('document.querySelector('+json.dumps('[data-grid="'+grid+'"]')+').click()')
 js('document.querySelector("#quantity").value='+json.dumps(quantity)+';document.querySelector("#quantity").dispatchEvent(new Event("change"))')
 js('new Promise(r=>setTimeout(r,1500))')
 assert js('document.querySelectorAll(".fieldrow img").length')==30
 assert js('Array.from(document.querySelectorAll(".fieldrow img")).every(i=>i.complete&&i.naturalWidth===768)')
assert js('motions.examples.length')==14
assert js('Array.from(document.querySelectorAll("#motion img")).every(i=>i.complete&&i.naturalWidth>0)')
assert js('strong.rows.length')==16
assert js('frontier.models')==25
assert js('sensitivity.results.length')==5
assert js('document.querySelector("#r8Sensitivity").textContent.includes("none of the five")')
assert js('document.querySelector("#supportMode").value')=='common'
assert js('document.querySelector("#strong").textContent.includes("Same native physical support")')
js('document.querySelector("#supportMode").value="nodes";document.querySelector("#supportMode").dispatchEvent(new Event("change"))')
assert js('document.querySelector("#strong").textContent.includes("Original supported grid-node")')
js('document.querySelector("#supportMode").value="common";document.querySelector("#supportMode").dispatchEvent(new Event("change"))')
assert js('document.querySelector("#heldout").textContent.includes("versus fixed C")')
Path('results/pinball_specialization/tuning2-dashboard.png').write_bytes(base64.b64decode(call('Page.captureScreenshot',dict(format='png'))['data']))
js('document.querySelector("#figures").scrollIntoView()')
Path('results/pinball_specialization/tuning2-fields.png').write_bytes(base64.b64decode(call('Page.captureScreenshot',dict(format='png'))['data']))
print('PASS: A/B/C/D/R12,7recordings,30heldoutfields,native64/16,14particleexamples,common/legacy masks,25model171motorpairfrontier')
call('Browser.close')
