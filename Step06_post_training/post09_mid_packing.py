"""Generic offline packing of immutable All-token conversations into next-token blocks."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np
from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
from .post03_sft_data import (open_sft_writers, finalize_sft_data, verify_post_training_data,
                             sha256_file)

POLICY = 'stream_overlap_1_bos_target_masked_v1'


def packed_blocks(documents, context):
    if type(context) is not int or context < 1:
        raise ValueError('Invalid context length')
    ids=np.empty(0,dtype='<u4'); mask=np.empty(0,dtype='u1')
    for x,y in documents:
        x=np.asarray(x); y=np.asarray(y)
        if (x.ndim!=1 or y.ndim!=1 or not 2<=len(x)<=context+1 or len(x)!=len(y)
                or x.dtype.kind not in 'iu' or x.min()<0 or x.max()>=2**32
                or y[0]!=0 or not np.all(y[1:]==1)):
            raise ValueError('Invalid All-token source conversation')
        ids=np.concatenate((ids,x.astype('<u4'))); mask=np.concatenate((mask,y.astype('u1')))
        while len(ids)>=context+1:
            a=ids[:context+1].copy(); b=mask[:context+1].copy(); b[0]=0
            yield a,b
            ids=ids[context:]; mask=mask[context:]
    if len(ids)>1:
        b=mask.copy(); b[0]=0; yield ids.copy(),b


def pack_mid_dataset(source, output, tokenizer, context, *, expected_sha256, seed=42):
    """Build separate splits; verify full stream readback before atomic publication.

    Input is the sft_v1 container with un-packed All-token conversation masks.
    Output stays sft_v1 compatible. Cross-document causal attention is allowed.
    Existing data is never replaced. Report is returned, not added to dataset.
    """
    source,output=Path(source).resolve(),Path(output).resolve()
    if output.exists() or output.is_relative_to(source):
        raise FileExistsError(output)
    if type(seed) is not int or not 0<=seed<2**32:
        raise ValueError('Invalid packing seed')
    verify_post_training_data(source,tokenizer,context,stage='mid_training',expected_sha256=expected_sha256)
    original=json.loads((source/'manifest.json').read_bytes())
    bos=tokenizer.encode_special('<|bos|>'); reports={}; sourcehashes={}
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent,prefix='.mid-packing-') as tmp:
        root=Path(tmp)/'dataset'
        with open_sft_writers(root,tokenizer,context) as writers:
            for split in ('train','val'):
                c=IndexedTokenCorpus(source/split); m=np.memmap(source/f'{split}.mask.bin',dtype='u1',mode='r')
                order=np.random.default_rng(seed).permutation(len(c)) if split=='train' else np.arange(len(c))
                order_sha=hashlib.sha256(order.astype('<u8').tobytes()).hexdigest()
                hi,hm=hashlib.sha256(),hashlib.sha256(); count=sup=0
                def docs():
                    nonlocal count,sup
                    for i in order:
                        a,b=map(int,c.offsets[int(i):int(i)+2]);x,y=c.tokens[a:b],m[a:b]
                        if int(x[0])!=bos: raise ValueError('Source conversation lacks BOS')
                        hi.update(x.astype('<u4').tobytes());hm.update(y.tobytes());count+=len(x);sup+=int(y.sum(dtype=np.int64))
                        yield x,y
                for x,y in packed_blocks(docs(),context):writers[split].append(x.tolist(),y)
                if (count!=original['splits'][split]['tokens'] or sup!=original['splits'][split]['supervised_tokens'] or sup!=writers[split].stats['supervised_tokens']):
                    raise ValueError('Packing conservation failed')
                sourcehashes[split]=hashlib.sha256(f'{expected_sha256}:{split}:{POLICY}:{order_sha}'.encode()).hexdigest()
                reports[split]=dict(stream_tokens=count,supervised_tokens=sup,stream_sha256=hi.hexdigest(),mask_sha256=hm.hexdigest(),order_sha256=order_sha,blocks=writers[split].stats['retained'])
        finalize_sft_data(root,tokenizer,context,writers,sourcehashes)
        digest=sha256_file(root/'manifest.json')
        verify_post_training_data(root,tokenizer,context,stage='mid_training',expected_sha256=digest)
        for split in ('train','val'):
            c=IndexedTokenCorpus(root/split);m=np.memmap(root/f'{split}.mask.bin',dtype='u1',mode='r')
            hi,hm=hashlib.sha256(),hashlib.sha256();count=sup=0;prev=None
            for i in range(len(c)):
                a,b=map(int,c.offsets[i:i+2]);x,y=c.tokens[a:b],m[a:b]
                if (i and int(x[0])!=prev) or (i<len(c)-1 and len(x)!=context+1):raise ValueError('Packing boundary mismatch')
                j=int(i>0);hi.update(x[j:].astype('<u4').tobytes());hm.update(y[j:].tobytes());count+=len(x)-j;sup+=int(y.sum(dtype=np.int64));prev=int(x[-1])
            r=reports[split]
            if (count,sup,hi.hexdigest(),hm.hexdigest())!=(r['stream_tokens'],r['supervised_tokens'],r['stream_sha256'],r['mask_sha256']):raise ValueError('Packed stream readback mismatch')
            r['readback_pass']=True
        if output.exists():raise FileExistsError(output)
        root.rename(output)
    return dict(policy=POLICY,source_manifest_sha256=expected_sha256,packed_manifest_sha256=digest,stream_digest_encoding='uint32_le',context_length=context,seed=seed,splits=reports)


def main():
    from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','output','tokenizer','source-sha256'):p.add_argument('--'+name,required=True)
    p.add_argument('--context-length',type=int,required=True);p.add_argument('--seed',type=int,default=42)
    a=p.parse_args();print(json.dumps(pack_mid_dataset(a.source,a.output,ByteLevelBPETokenizer.load(a.tokenizer),a.context_length,expected_sha256=a.source_sha256,seed=a.seed),indent=2))


if __name__=='__main__':main()
