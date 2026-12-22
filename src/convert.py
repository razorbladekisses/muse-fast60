from pathlib import Path
import argparse, hashlib, re, math, struct, os, tempfile
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
from draft_variant import gg, readindex, digest, convert

INPUT_HASH = '9702613972c227f2d0597b48967190cc1b06d5f1168b7d99a111e95047c1fbfc'
OUTPUTS = {
    'iq3': ('4e47c857ffe4e931d470e59c8c6cc5fe65677d2f6626bc576e3630c834b1077e', 1317561632),
    'iq2': ('05d1d3af64961c70d2bd11da692e7a35d0760bf11909d4d60d37c844ee316503', 1192961312),
}
Q8, Q4K, IQ3XXS, IQ2S = 8, 12, 18, 22
DEQUANT = {Q8:gg.dequantize_row_q8_0, Q4K:gg.dequantize_row_q4_K}
for op in DEQUANT.values():
    op.argtypes=[c.c_void_p,c.c_void_p,c.c_int64]
    op.restype=None
gg.ggml_quantize_init.argtypes=[c.c_int]
gg.ggml_quantize_init.restype=None

def new_type(name, old, mode):
    if re.fullmatch(r'blk\.[0-4]\.(ffn|attn)_conv_proj\.weight',name):
        return Q4K
    if re.fullmatch(r'blk\.[0-4]\.attn_(q|output)\.weight',name):
        return IQ3XXS
    if re.fullmatch(r'blk\.[0-4]\.ffn_(gate|up|down)\.weight',name):
        return IQ2S if mode=='iq2' else IQ3XXS
    return old

def block(job):
    src, dst, cols, rows, buf=job
    values=(c.c_float*(rows*cols))()
    DEQUANT[src](buf,values,rows*cols)
    size=gg.ggml_row_size(dst,cols)*rows
    result=(c.c_byte*size)()
    if gg.ggml_quantize_chunk(dst,values,result,0,rows,cols,None)!=size:
        raise RuntimeError('Short quantized block')
    return bytes(result)

def exact(fp,n):
    data=fp.read(n)
    if len(data)!=n:
        raise ValueError('Unexpected end of file')
    return data

def build(source,out,mode):
    # Precompute offsets for the table. The surrounding GGUF metadata stays
    # unchanged. As in other mixed files, the tensor records specify each type.
    h,t=readindex(source)
    if len(t)!=81:
        raise ValueError('Unexpected draft tensor count')
    plans=[]
    offset=0
    changes=0
    for off,name,dims,ty,pos in t:
        dt=new_type(name,ty,mode)
        cols=dims[0]
        rows=math.prod(dims[1:])
        size=gg.ggml_row_size(dt,cols)*rows
        struct.pack_into('<IQ',h,pos,dt,offset)
        plans.append((off,name,ty,dt,cols,rows,size))
        offset+=(size+31)//32*32
        changes+=ty!=dt
    if changes!=35 or offset+len(h)!=OUTPUTS[mode][1]:
        raise ValueError('Unexpected output layout')
    out.write(h)
    with ThreadPoolExecutor(max_workers=5) as pool:
        for off,name,ty,dt,cols,rows,size in plans:
            source.seek(len(h)+off)
            if ty==dt:
                out.write(exact(source,size))
            else:
                if ty not in DEQUANT:
                    raise ValueError('Unsupported tensor '+name)
                gg.ggml_quantize_init(dt)
                step=64 if cols==19968 else 192
                def jobs():
                    for first in range(0,rows,step):
                        nr=min(step,rows-first)
                        yield ty,dt,cols,nr,exact(source,gg.ggml_row_size(ty,cols)*nr)
                for data in pool.map(block,jobs()):
                    out.write(data)
                print(name,ty,'->',dt,flush=True)
            out.write(b'\0'*(-size%32))

def main():
    ap=argparse.ArgumentParser(description="Prepare the Q4_K_M DFlash2 file or compress the prepared file.")
    ap.add_argument("stage",choices=["prepare","compact"])
    ap.add_argument("source",type=Path)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    dest=args.output.resolve()
    if dest.exists() or dest.suffix.lower()!=".gguf":
        ap.error("Choose a new .gguf output path")
    expected,size=INPUT_HASH,1780153632
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        new=Path(td)/"draft.gguf"
        if args.stage=="prepare":
            convert(args.source,new)
        else:
            if digest(args.source)!=INPUT_HASH:
                ap.error("Expected the prepared Q8_0 convolution draft")
            expected,size=OUTPUTS["iq2"]
            with args.source.open("rb") as src,new.open("xb") as out:
                build(src,out,"iq2")
        if new.stat().st_size!=size or digest(new)!=expected:
            raise RuntimeError("Conversion mismatch. Check the input and ggml-base build.")
        new.rename(dest)
    print("Verified",dest,expected)

if __name__=="__main__":
    main()
