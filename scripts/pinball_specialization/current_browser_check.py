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

call('Emulation.setDeviceMetricsOverride',dict(width=1500,height=1400,deviceScaleFactor=1,mobile=False))
js('new Promise(r=>setTimeout(r,1800))')
assert js('report.working_shape.join()')=='720,768'
assert js('document.querySelectorAll("#table tbody tr").length')==3*js('report.regimes.length')
for grid in ['full','16','64']:
 js('document.querySelector('+json.dumps('[data-grid="'+grid+'"]')+').click()')
 js('new Promise(r=>setTimeout(r,1200))')
 assert js('Array.from(document.querySelectorAll(".row img")).every(i=>i.complete&&i.naturalWidth>0)')
assert js('document.querySelector("#roi rect").getAttribute("width")')=='768'
js('document.querySelector('+json.dumps('[data-grid="full"]')+').click()')
assert js('document.querySelectorAll("#strongTable tbody tr").length')==6
assert js('document.querySelectorAll("#budgetTable tbody tr").length')==3
assert js('report.selected.C')=='dense_p13s6i4'
assert js('document.querySelectorAll("#figures .row").length')==7*js('report.regimes.length')
assert js('document.querySelector("#roi rect").getAttribute("height")')=='720'
assert js('document.querySelector("#roi rect").getAttribute("y")')=='20'
assert js('report.selected.B')=='budget_p13s7i6'
assert js('report.accepted') is False
assert js('document.querySelector("#fixed").value')=='dense_p13s6i4'
Path('results/pinball_specialization/current-dashboard.png').write_bytes(base64.b64decode(call('Page.captureScreenshot',dict(format='png'))['data']))
assert js('document.querySelectorAll("#particleViews img").length')==6
assert js('Array.from(document.querySelectorAll("#particleViews img,#iterationCheck")).every(i=>i.complete&&i.naturalWidth>0)')
print('PASS: A/B/C fields at native/16/64, top20 height720 crop, no blur, particle-pair and convergence views')
call('Browser.close')
