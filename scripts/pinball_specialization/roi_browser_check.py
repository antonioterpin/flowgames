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

page=json.load(urllib.request.urlopen('http://127.0.0.1:9224/json'))[0]
url=page['webSocketDebuggerUrl'];path=url.split('9224',1)[1]
sock=socket.create_connection(('127.0.0.1',9224),timeout=30)
key=base64.b64encode(os.urandom(16)).decode()
sock.sendall((f'GET {path} HTTP/1.1\r\nHost: 127.0.0.1:9224\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\nOrigin: http://127.0.0.1:9224\r\n\r\n').encode())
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

call('Page.navigate',dict(url='http://100.93.224.45:8766/roi-study.html'))
call('Emulation.setDeviceMetricsOverride',dict(width=1500,height=1400,deviceScaleFactor=1,mobile=False))
js('new Promise(r=>setTimeout(r,2200))')
assert js('report.records.length')==3
assert js('report.scope')=='roi'
assert js('report.engine')=='jax'
assert js('report.same_support')==True
assert js('report.selection.parent_crop.join()')=='255,20,768,720'
for grid,quantity in [('full','vorticity'),('64','strain'),('16','perturbation')]:
 js('document.querySelector('+json.dumps('[data-grid="'+grid+'"]')+').click()')
 js('document.querySelector("#quantity").value='+json.dumps(quantity)+';document.querySelector("#quantity").dispatchEvent(new Event("change"))')
 js('new Promise(r=>setTimeout(r,1200))')
 assert js('document.querySelectorAll(".row img").length')==27
 assert js('Array.from(document.querySelectorAll(".row img")).every(i=>i.complete&&i.naturalWidth===512)')
js('document.querySelector("#scope").value="roi";document.querySelector("#scope").dispatchEvent(new Event("change"))')
js('new Promise(r=>setTimeout(r,1500))')
assert js('report.scope')=='roi'
js('document.querySelector("#scope").value="full";document.querySelector("#scope").dispatchEvent(new Event("change"))')
js('new Promise(r=>setTimeout(r,1500))')
assert js('report.scope')=='full'
js('document.querySelector("#engine").value="gpu";document.querySelector("#engine").dispatchEvent(new Event("change"))')
js('new Promise(r=>setTimeout(r,1500))')
assert js('report.engine')=='jax'
assert js('report.model.name')=='mid_13'
assert js('Array.from(document.querySelectorAll(".row img")).every(i=>i.complete&&i.naturalWidth===512)')
js('document.querySelector("#scope").value="roi";document.querySelector("#scope").dispatchEvent(new Event("change"))')
js('new Promise(r=>setTimeout(r,1500))')
assert js('report.scope')=='roi'
assert js('report.engine')=='jax'
assert js('Array.from(document.querySelectorAll(".row img")).every(i=>i.complete&&i.naturalWidth===512)')
js('document.querySelector("#engine").value="cv";document.querySelector("#engine").dispatchEvent(new Event("change"))')
js('document.querySelector("#scope").value="full";document.querySelector("#scope").dispatchEvent(new Event("change"))')
js('new Promise(r=>setTimeout(r,1500))')
js('document.querySelector("#engine").value="gpu";document.querySelector("#engine").dispatchEvent(new Event("change"))')
js('document.querySelector("#scope").value="roi";document.querySelector("#scope").dispatchEvent(new Event("change"))')
js('new Promise(r=>setTimeout(r,1500))')
assert js('report.engine')=='jax'
assert js('report.scope')=='roi'
Path('results/pinball_specialization/roi-dashboard.png').write_bytes(base64.b64decode(call('Page.captureScreenshot',dict(format='png'))['data']))
print('PASS: three fixed ROIs, 27 recorded fields, native/64/16 controls, quantities, independent versus full-crop DIS')
call('Browser.close')
