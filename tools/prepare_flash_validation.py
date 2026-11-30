"""Create an isolated inference validation tree; never alter the input checkout.

Usage (Linux): python tools/prepare_flash_validation.py SOURCE DESTINATION
SOURCE must already contain the A/B/C and async FP8 patches for FA 2.7.4.post1.
The output supports aligned 64/128 heads, no backward/ALiBi/local/softcap/dropout.
"""
import argparse
from pathlib import Path
import re
import shutil

FLAGS=['FLASHATTENTION_DISABLE_'+s for s in ['ALIBI','LOCAL','SOFTCAP','DROPOUT','UNEVEN_K']]
def prepare(source,destination):
    source,destination=Path(source).resolve(),Path(destination).resolve()
    if destination.exists() or destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError('destination must be new and separate from source')
    api=source/'csrc/flash_attn/flash_api.cpp'
    if 'mha_fwd_kvcache_fp8_async' not in api.read_text():
        raise ValueError('apply tools/patch_flash_async.py first')
    destination.mkdir(parents=True)
    for p in source.iterdir():
        if p.is_file() and p.suffix!='.so' and not p.name.endswith('.full-build'):
            shutil.copy2(p,destination/p.name)
    shutil.copytree(source/'flash_attn',destination/'flash_attn',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (destination/'csrc').mkdir()
    shutil.copytree(source/'csrc/flash_attn',destination/'csrc/flash_attn',ignore=shutil.ignore_patterns('*.before-async','*.full-build'))
    (destination/'csrc/cutlass').symlink_to(source/'csrc/cutlass',target_is_directory=True)
    p=destination/'setup.py';s=p.read_text()
    s='\n'.join(line for line in s.split('\n') if not ('"csrc/flash_attn/src/flash_' in line and '.cu"' in line and not ('flash_fwd_' in line and re.search(r'hdim(?:64|128)_',line))))
    p.write_text(s)
    p=destination/'csrc/flash_attn/src/static_switch.h';s=p.read_text();i=s.index('#define HEADDIM_SWITCH')
    s=s[:i]+'''#define HEADDIM_SWITCH(HEADDIM, ...) \\
 [&] { \\
 if (HEADDIM <= 64) { constexpr static int kHeadDim=64; return __VA_ARGS__(); } \\
 else if (HEADDIM <= 128) { constexpr static int kHeadDim=128; return __VA_ARGS__(); } \\
 else { TORCH_CHECK(false, "Validation build supports head_dim <= 128 only"); } \\
 }()
'''
    p.write_text('\n'.join('#define '+f for f in FLAGS)+'\n'+s)
    p=destination/'csrc/flash_attn/flash_api.cpp';s=p.read_text();i=s.index('void run_mha_bwd(');start=s.index('{',i);level=1;end=start+1
    while level:level+=(s[end]=='{')-(s[end]=='}');end+=1
    s=s[:i]+'''void run_mha_bwd(Flash_bwd_params &params, cudaStream_t stream) {
 TORCH_CHECK(false, "Forward-only FP8 validation build");
}'''+s[end:];p.write_text(s)
    (destination/'VALIDATION_SCOPE.txt').write_text('Forward-only 64/128 validation; disabled optional templates:\n'+'\n'.join(FLAGS)+'\nNo claim of full-library feature support.\n')
    return destination

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('source',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
    print('Prepared',prepare(a.source,a.destination))
if __name__=='__main__':main()
