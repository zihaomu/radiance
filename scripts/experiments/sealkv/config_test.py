"""Offline parser regression for the two optional formats. No weights are loaded."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

example=Path(__file__).with_name('qwen4.yaml').read_text()
binary=Path(sys.argv[1]).resolve()
production=len(sys.argv)>2 and sys.argv[2]=='stock'
with tempfile.TemporaryDirectory() as td:
    cfg=Path(td)/'config.yaml'

    def verify(text,ok):
        cfg.write_text(text)
        p=subprocess.run([str(binary),'--config',str(cfg),'--check'],env=os.environ,
                         stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        if (p.returncode==0)!=ok:
            raise AssertionError((ok,p.stdout,text))

    for name in ('i8','bf16','i4r','i6r'):
        verify(example.replace('seal-d',name),True)
    for name in ('seal-b','seal-d'):
        valid=example.replace('seal-d',name)
        verify(valid,not production)
        verify(valid.replace('tokens: 3','tokens: 0'),not production)
        for old,new in [('tp: 2','tp: 1'),('seqs: 1','seqs: 2'),('tokens: 2048','tokens: 4096'),
                        ('tokens: 3','tokens: 2'),('cache: true','cache: false'),
                        ('streaming: "off"','streaming: "on"'),('cache-mib: 0','cache-mib: 128')]:
            assert old in valid
            verify(valid.replace(old,new),False)
    print('22 configuration checks passed')
