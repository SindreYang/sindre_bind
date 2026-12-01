"""Read verified upstream archives, emitting only source files for vendoring."""
import base64
import hashlib
import io
import urllib.request
import zipfile

SOURCES = {
    'srmp': ('https://pub.ista.ac.at/~vnk/software/SRMP-v1.02.zip', 'cba7c740dcf05ef5cee78b2a68ae8ab8b1e8acf9461a50b1520e06f130823824'),
    'touch_expand': ('https://www.csd.uwo.ca/faculty/yuri/Implementations/TouchExpand.zip', '6197dbd21fc091ad25a9d6c7bf28dc60c4e3be94e0e6c3e58f9f30750c6766ec'),
}
for name, (url, digest) in SOURCES.items():
    request = urllib.request.Request(url, headers={'User-Agent': 'sindre_bind research source inspection'})
    with urllib.request.urlopen(request, timeout=35) as response:
        payload = response.read(20 * 1024 * 1024 + 1)
    assert hashlib.sha256(payload).hexdigest() == digest, f'{name}: unexpected archive hash'
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for item in archive.infolist():
            path = item.filename
            if name == 'srmp':
                if not path.startswith('SRMP-v1.02/'):
                    continue
                path = path.removeprefix('SRMP-v1.02/')
                if not (path.startswith(('Algs/', 'FactorTypes/')) and path.endswith(('.h', '.cpp')) or path in ('SRMP.h', 'COPYING.TXT', 'CHANGES.TXT', 'README.TXT', 'Makefile')):
                    continue
            else:
                if path not in ('TouchExpand.cpp','TouchExpand.h','Readme.txt','maxflow/block.h','maxflow/graph.h','maxflow/graph.cpp','maxflow/maxflow.cpp','maxflow/README.TXT'):
                    continue
            data = archive.read(item)
            if len(data) > 100000:
                raise ValueError(f'Unexpected size of {path}')
            print(f'SRC_BEGIN {name} {path} {len(data)} {hashlib.sha256(data).hexdigest()}', flush=True)
            encoded = base64.b64encode(data).decode('ascii')
            for start in range(0,len(encoded),1024):
                print('SRC_CHUNK ' + encoded[start:start+1024])
            print('SRC_END', flush=True)
