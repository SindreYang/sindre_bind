"""Inspect pinned upstream archives; never execute downloaded code."""
import hashlib
import io
import urllib.request
import zipfile

SOURCES = {
    'SRMP': 'https://pub.ista.ac.at/~vnk/software/SRMP-v1.02.zip',
    'TouchExpand': 'https://www.csd.uwo.ca/faculty/yuri/Implementations/TouchExpand.zip',
}
for name, url in SOURCES.items():
    print(f'===== {name} {url}', flush=True)
    try:
        request = urllib.request.Request(url, headers={'User-Agent': 'sindre_bind research source inspection'})
        with urllib.request.urlopen(request, timeout=35) as response:
            payload = response.read(20 * 1024 * 1024 + 1)
        if len(payload) > 20 * 1024 * 1024:
            raise ValueError('archive too large')
        print('SHA256:', hashlib.sha256(payload).hexdigest(), flush=True)
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            for item in archive.infolist():
                print(f'{item.filename}: {item.file_size}')
            for item in archive.infolist():
                filename = item.filename.lower().rsplit('/', 1)[-1]
                if item.file_size > 100000 or not item.file_size:
                    continue
                if ('readme' in filename or 'license' in filename or filename.endswith(('.h', '.hpp'))
                        or filename in ('makefile', 'cmakelists.txt')):
                    print('===== BEGIN', item.filename, flush=True)
                    print(archive.read(item).decode('utf-8', errors='replace'))
                    print('===== END', item.filename, flush=True)
    except Exception as exc:
        print(f'UPSTREAM_DOWNLOAD_FAILED: {name}: {exc}', flush=True)
