"""Restore a matching Kaggle V3 pilot from a compact archive or its numbered parts."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile
from contextlib import ExitStack

BASE_SHA = "213b4c4475310c2bb908a514539834ca138c5e7faafdf0e5c3a80a3c36235e7e"
EXPECTED = {
    100:"5c770d819a32abdff29f4f1272f15c61a4d53478e2eb7f9659564c0daf1bb488",
    200:"93d8d77dee43f5c39702f32182388ec4802a2f3baa5f16e290c7db2d9ae17bf7",
    300:"4fb120aa96ce8e3d639cc626c68a04521d97167a502180f1c2249023b51f9f2f",
}

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def restore(base, archive, folder, want):
    if folder.exists():
        raise FileExistsError(folder)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        candidate=Path(tmp)/folder.name
        shutil.copytree(base,candidate,ignore=shutil.ignore_patterns('model.safetensors'))
        weights=candidate/'model.safetensors'
        with zipfile.ZipFile(archive) as z, (base/'model.safetensors').open('rb') as old, weights.open('wb') as new:
            old_start=8+int.from_bytes(old.read(8),'little')
            old_index=json.loads(old.read(old_start-8))
            header=z.read('header')
            new.write(header)
            for key,entry in json.loads(header[8:]).items():
                if key=='__metadata__':
                    continue
                a,b=entry['data_offsets']
                new.seek(len(header)+a)
                if str(a) in z.namelist():
                    data=z.read(str(a))
                else:
                    x,y=old_index[key]['data_offsets']
                    old.seek(old_start+x)
                    data=old.read(y-x)
                if len(data)!=b-a:
                    raise ValueError('Bad tensor length')
                new.write(data)
            meta=z.read('v3.json')
            if json.loads(meta)['sha256']!=want:
                raise ValueError('Wrong checkpoint metadata')
            (candidate/'v3.json').write_bytes(meta)
        if sha(weights)!=want:
            raise ValueError('Restored weights failed checksum')
        candidate.rename(folder)

def main():
    root=Path(__file__).resolve().parents[1]
    step=int(sys.argv[1]) if len(sys.argv)>1 else 100
    want=EXPECTED[step]
    base=root/'outputs/cw-policy/backup/policy'
    dest=root/'outputs/kaggle/results'
    dest.mkdir(parents=True,exist_ok=True)
    prefix=f'DriveArm-{step}-delta'
    with ExitStack() as stack:
        for path in [dest,Path.home()/'Downloads']:
            archive=path/(prefix+'.zip')
            if zipfile.is_zipfile(archive):
                break
            chunks=sorted(path.glob(prefix+'.part[0-9][0-9]'))
            if chunks:
                archive=stack.enter_context(tempfile.TemporaryFile(dir=dest))
                for i,p in enumerate(chunks,1):
                    if p.name!=f'{prefix}.part{i:02d}':
                        raise SystemExit(f'Missing part {i}')
                    with p.open('rb') as f:
                        shutil.copyfileobj(f,archive)
                if not zipfile.is_zipfile(archive):
                    raise SystemExit('Incomplete parts. Check the last part number in Kaggle.')
                break
        else:
            raise SystemExit(f'Put {prefix}.zip or all numbered parts in Downloads or {dest}')
        if sha(base/'model.safetensors')!=BASE_SHA:
            raise SystemExit('Expected original V2-7500 weights')
        folder=dest/f'v3-{step:05d}'
        restore(base,archive,folder,want)
        print('Verified',folder,want)

if __name__=='__main__':
    main()
