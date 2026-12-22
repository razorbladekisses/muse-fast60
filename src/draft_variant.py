"""Create an optional local draft variant. Preserve every main-model weight and the draft's QAT blocks."""
from pathlib import Path
import ctypes as c,sys,math,struct,hashlib,json
import os
if not __debug__ or os.name!='nt':
 raise RuntimeError('Use Windows Python without -O')
gg=c.CDLL(str(Path(os.environ['MUSE_GGML_BASE']).resolve(strict=True)))
V,L,I=c.c_void_p,c.c_int64,c.c_int
gg.ggml_bf16_to_fp32_row.argtypes=[V,V,L];gg.ggml_bf16_to_fp32_row.restype=None
gg.ggml_quantize_chunk.argtypes=[I,V,V,L,L,L,V];gg.ggml_quantize_chunk.restype=c.c_size_t
gg.ggml_row_size.argtypes=[I,L];gg.ggml_row_size.restype=c.c_size_t
TYPES={'q8':8,'q4':2,'q5':6,'q6':14,'bf16':30,'f16':1}
def readindex(f):
 def num(fmt):
  return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
 def rawstr():
  return f.read(num('Q')).decode('utf8')
 def skip(t,n=1):
  if t==8:
   for i in range(n):f.seek(num('Q'),1)
  elif t==9:
   for i in range(n):skip(num('I'),num('Q'))
  else:f.seek(n*struct.calcsize('<'+'B b H h I i f ? x x Q q d'.split()[t]),1)
 assert f.read(4)==b'GGUF' and num('I')==3
 nt,nkv=num('Q'),num('Q')
 for i in range(nkv):rawstr();skip(num('I'))
 tab=[]
 for i in range(nt):
  name=rawstr();shape=[num('Q') for j in range(num('I'))];pos=f.tell();ty,off=num('I'),num('Q')
  tab.append((off,name,shape,ty,pos))
 assert len(tab)==81
 start=(f.tell()+31)//32*32
 f.seek(0); h=bytearray(f.read(start))
 return h,sorted(tab)
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def convert(DRAFT,dest,conv='q8',sel='bf16',fc='same'):
 assert digest(DRAFT)=='06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9'
 assert dest!=DRAFT and not dest.exists()
 tmp=dest.with_suffix('.writing')
 with DRAFT.open('rb') as src, tmp.open('xb') as out:
  h,tab=readindex(src)
  out.write(h);changes=0;diff=0
  for ix,(off,name,shape,ty,pos) in enumerate(tab):
   size=gg.ggml_row_size(ty,shape[0])*math.prod(shape[1:]);nrow=math.prod(shape[1:])
   src.seek(len(h)+off)
   dstty=ty
   if 'conv_proj.weight' in name:dstty=TYPES[conv]
   if name.startswith(('selector_predecessor','selector_successor')):dstty=TYPES[sel]
   if name=='fc.weight' and fc!='same':dstty=TYPES[fc]
   o=out.tell()-len(h)
   struct.pack_into('<IQ',h,pos,dstty,o)
   if dstty==ty:
    data=src.read(size); assert len(data)==size
    out.write(data)
   else:
    assert ty==30 or name=='fc.weight'
    chunk=1024 if shape[0]<10000 else 128
    for i in range(0,nrow,chunk):
     nr=min(chunk,nrow-i);ns=nr*shape[0]
     arr=src.read(gg.ggml_row_size(ty,shape[0])*nr)
     floats=(c.c_float*ns)()
     if ty==30:gg.ggml_bf16_to_fp32_row(arr,floats,ns)
     else:
      dq=gg.dequantize_row_q4_K;dq.argtypes=[V,V,L];dq.restype=None;dq(arr,floats,ns)
     outsize=gg.ggml_row_size(dstty,shape[0])*nr
     buf=(c.c_byte*outsize)()
     written=gg.ggml_quantize_chunk(dstty,floats,buf,0,nr,shape[0],None)
     assert written==outsize,(name,written,outsize)
     out.write(buf)
    changes+=1
   diff+=size-(out.tell()-len(h)-o)
   out.write(b'\0'*(-out.tell()%32))
  out.seek(0);out.write(h)
 with tmp.open('rb') as g:
  hnew,tnew=readindex(g);assert h==hnew
  for j,(o,n,sh,ty,po) in enumerate(tnew):
   actualend=o+gg.ggml_row_size(ty,sh[0])*math.prod(sh[1:])
   assert (actualend+31)//32*32==(tnew[j+1][0] if j+1<len(tnew) else tmp.stat().st_size-len(h))
 tmp.rename(dest)
 print(dest.name,changes,'tensors changed',round(diff/1048576,1),'MiB saved',dest.stat().st_size,digest(dest),flush=True)
