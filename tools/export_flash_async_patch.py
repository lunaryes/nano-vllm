"""Export and apply-check the combined A/B/C + async patch against official sdist."""
import argparse
import difflib
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.patch_flash_attention import patch_sources
from tools.patch_flash_async import patch

FILES=['csrc/flash_attn/flash_api.cpp','csrc/flash_attn/src/flash.h',
       'csrc/flash_attn/src/flash_fwd_kernel.h','csrc/flash_attn/src/flash_fwd_launch_template.h']
HEADERS=['nanovllm_fp8_load.h','nanovllm_scalar_bf16_load.h','nanovllm_async_fp8_load.h']
def export(archive,output):
    with tarfile.open(archive) as tar:
        original={rel:tar.extractfile('flash_attn-2.7.4.post1/'+rel).read().decode('utf-8') for rel in FILES}
    with TemporaryDirectory(prefix='flash-async-patch-') as temp:
        root=Path(temp)/'source';verify=Path(temp)/'verify'
        for base in [root,verify]:
            for rel,s in original.items():
                p=base/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf-8')
        for step in [patch_sources,patch]:
            for path,s in step(root).items():path.write_text(s,encoding='utf-8')
        result=[]
        for rel in FILES+['csrc/flash_attn/src/'+n for n in HEADERS]:
            result.extend(difflib.unified_diff(original.get(rel,'').splitlines(True),(root/rel).read_text().splitlines(True),fromfile='a/'+rel,tofile='b/'+rel))
        text=''.join(result)
        subprocess.run(['git','-C',str(verify),'init','-q'],check=True)
        subprocess.run(['git','-C',str(verify),'apply','--check','-'],input=text,text=True,check=True)
        output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);output.write_bytes(text.encode('utf-8'))
        print('Apply-check passed; exported',output,'bytes',len(text.encode('utf-8')))
if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--archive',type=Path,default=Path('third_party/flash_attn-2.7.4.post1.tar.gz'));p.add_argument('--out',type=Path,default=Path('cuda/flash-attention-v2.7.4.post1-fp8.patch'));a=p.parse_args();export(a.archive,a.out)
