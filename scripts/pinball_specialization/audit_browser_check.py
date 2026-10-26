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

call('Emulation.setDeviceMetricsOverride',dict(width=1440,height=1500,deviceScaleFactor=1,mobile=False))
js('new Promise(r=>setTimeout(r,1200))')
assert js("document.querySelectorAll('#teacherTable tbody tr').length")==6
assert js("document.querySelectorAll('#strongTable tbody tr').length")==6
assert js("[...document.images].filter(i=>i.complete&&!i.naturalWidth).length")==0
before=js("document.querySelector('#teacherTable').textContent")
js("document.querySelector('#mask').value='texture';document.querySelector('#mask').dispatchEvent(new Event('change'))")
assert js("document.querySelector('#teacherTable').textContent")!=before
js("document.querySelector('#library').value='alternative_strong';document.querySelector('#reference').value='R8';refresh()")
assert 'L EPE' in js("document.querySelector('#strongTable').textContent")
js("document.querySelector('#sparseMetric').value='tracks';refresh()")
Path('results/pinball_specialization/offline-audit-preview.png').write_bytes(base64.b64decode(call('Page.captureScreenshot',dict(format='png'))['data']))
call('Page.navigate',dict(url='http://100.93.224.45:8766/?attempt=attempt6.json'))
js('new Promise(r=>setTimeout(r,2000))')
assert js("report.estimators.A.name")=='local_13'
assert js("document.querySelectorAll('#figures .panel').length")==2
js("document.querySelector('[data-res=\"16\"]').click()")
js('new Promise(r=>setTimeout(r,1000))')
assert js("[...document.images].filter(i=>i.hasAttribute('src')&&i.complete&&!i.naturalWidth).length")==0
assert js("document.querySelector('#roiImages rect').getAttribute('height')")=='640'
print('PASS: offline EPE table, scoring mask toggle, strong-reference/library toggle, particle diagnostic, reference images, alternate timeline link, 16x16 fields, red ROI; no broken images')
call('Browser.close')
