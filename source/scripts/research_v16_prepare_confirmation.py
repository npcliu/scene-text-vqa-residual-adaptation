#!/usr/bin/env python3
"""Prepare 400 new official-val image groups without model outputs."""
from collections import defaultdict,OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from maa.remote_zip import OfficialZip
from maa.research_data import BKTree,image_signature,corrupt
from maa.research_runtime import ROOT,STORAGE,atomic_json,digest_file,now
from maa.v16_runtime import PhaseRun,freeze


def rank(s):return hashlib.sha256(s.encode()).hexdigest()


def main():
    run=PhaseRun();reports=run.phase_reports;data=run.phase_storage/'confirmation_images';data.mkdir(exist_ok=True)
    annotation=STORAGE/'data/textvqa/TextVQA_0.5.1_val.json'
    old=[Path(run.config['data_manifest_directory'])/'joint_image_groups.json']
    old+=sorted(p for p in run.reports.glob('*/manifest.json') if p.parent!=reports)
    candidates_old=run.reports/'official_textvqa_val_confirmation_s42/candidate_selection.json'
    old.append(candidates_old)
    freeze(run,'data',{'official_split':'val','groups':400,'candidates':600,'questions_per_group':1,
        'clean_conditions':400,'noisy_conditions':800,'annotation_sha256':digest_file(annotation),
        'prior_metadata_sha256':{str(p):digest_file(p) for p in old},
        'selection_uses_model_outputs':False,'maximum_download_bytes':384*1024**2,
        'duplicate_criterion':'exact size+RGB or ahash<=4/aspect1%/thumbnail32 RMS<=8',
        'base_pretraining_overlap_unknown':True},['scripts/research_v16_prepare_confirmation.py','maa/v16_runtime.py','maa/research_data.py','maa/remote_zip.py'])
    if (reports/'confirmation_manifest.json').exists():print('Existing V16 confirmation manifest preserved');return
    excluded=set();prior={}
    def collect(value):
        if isinstance(value,dict):
            if 'image_id' in value:excluded.add(str(value['image_id']))
            if all(k in value for k in ('path','size','rgb_sha256','ahash64')):
                prior[(value['rgb_sha256'],value['path'])]=value
            for v in value.values():collect(v)
        elif isinstance(value,list):
            for v in value:collect(v)
    for p in old:collect(json.loads(p.read_text()))
    excluded.update(p.stem for p in (ROOT/'data/maa-datasets/TextVQA/ref').glob('*.jpg'))
    grouped=defaultdict(list)
    for q in json.loads(annotation.read_text())['data']:
        if str(q['image_id']) not in excluded:grouped[str(q['image_id'])].append(q)
    assert len(grouped)>=600,'Not enough unused official-val candidates; do not silently shrink confirmation'
    selected=[]
    for image_id in sorted(grouped,key=lambda x:rank('v16_val_group:'+x))[:600]:
        q=min(grouped[image_id],key=lambda q:rank('v16_val_question:'+str(q['question_id'])))
        selected.append({'image_id':image_id,'question_id':str(q['question_id']),'question':q['question'],'answers':q['answers']})
    atomic_json(reports/'data_candidate_selection.json',selected)
    atomic_json(reports/'data_status.json',{'utc':now(),'stage':'official_archive_index','model_calls':0})
    archive=OfficialZip('https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip')
    names=set(archive.zip.namelist())
    for c in selected:
        possible=[n for n in ['train_images/'+c['image_id']+'.jpg','train_val_images/'+c['image_id']+'.jpg'] if n in names]
        assert len(possible)==1;c['member']=possible[0]
    size=sum(archive.zip.getinfo(c['member']).file_size for c in selected)
    assert size<=384*1024**2;run.resource_check(size+64*1024**2)
    def download(c):
        path=data/(c['image_id']+'.jpg');provenance=archive.extract_member(c['member'],path)
        return dict(provenance,path=str(path),sha256=digest_file(path))
    sources=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,item in enumerate(pool.map(download,selected)):
            sources.append(item)
            if i%10==0 or i+1==len(selected):
                atomic_json(reports/'data_status.json',{'utc':now(),'stage':'download','completed':i+1,'total':600,'bytes':size,'model_calls':0})
                print(f'V16 official-val image {i+1}/600',flush=True)
    atomic_json(reports/'data_sources.json',{'archive':archive.reader.metadata(),'images':sources})
    exact=set();tree=BKTree();byhash=defaultdict(list);thumbs=OrderedDict()
    def add(s):
        exact.add((tuple(s['size']),s['rgb_sha256']));value=int(s['ahash64'],16);tree.add(value);byhash[value].append(s)
    def thumb(s):
        p=s['path']
        if p not in thumbs:
            with Image.open(p) as image:thumbs[p]=np.asarray(image.convert('RGB').resize((32,32),Image.Resampling.LANCZOS),dtype=np.float32)
            if len(thumbs)>1024:thumbs.popitem(last=False)
        return thumbs[p]
    for s in prior.values():add(s)
    groups=[];rejected=[]
    for c in selected:
        path=data/(c['image_id']+'.jpg');s=image_signature(path);reason=None
        if (tuple(s['size']),s['rgb_sha256']) in exact:reason='exact_RGB_duplicate'
        else:
            w,h=s['size']
            for candidate in tree.query(int(s['ahash64'],16),radius=4):
                for previous in byhash[candidate]:
                    ow,oh=previous['size']
                    if abs((w/h)/(ow/oh)-1)<=.01 and float(np.square(thumb(s)-thumb(previous)).mean())<=64:
                        reason='perceptual_near_duplicate';break
                if reason:break
        if reason:rejected.append({'image_id':c['image_id'],'reason':reason});continue
        groups.append(dict(c,image_path=str(path),group_id=rank(str(s['size'])+':'+s['rgb_sha256'])[:24],signature=s));add(s)
        if len(groups)==400:break
    assert len(groups)==400,'Duplicate audit left fewer than400; stop before predictions'
    groups.sort(key=lambda c:rank('v16_val_condition_order:'+c['question_id']))
    clean=[];noisy=[];cells=[(n,s) for n in ['gaussian_noise','gaussian_blur','jpeg','brightness'] for s in [1,2,3]]
    for i,g in enumerate(groups):
        with Image.open(g['image_path']) as image:image=image.convert('RGB')
        q={k:v for k,v in g.items() if k not in ['signature','member']}
        clean.append(dict(q,condition_id='v16_val_'+q['question_id']+'_clean',corruption={'name':'clean'},rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest()))
        for j in [0,1]:
            name,severity=cells[(2*i+j)%12]
            recipe={'name':name,'severity':severity,'seed':int(rank('v16_val_noise:'+q['question_id']+':'+str(j))[:8],16)}
            noisy.append(dict(q,condition_id='v16_val_'+q['question_id']+'_'+str(j),corruption=recipe,
                corrupted_rgb_sha256=hashlib.sha256(corrupt(image,recipe).tobytes()).hexdigest()))
    atomic_json(reports/'confirmation_manifest.json',{'official_split':'val','groups':groups,'clean':clean,'noisy':noisy,
        'excluded_duplicates':rejected,'excluded_prior_image_ids':len(excluded),'prior_signatures':len(prior),
        'model_calls_at_preparation':0,'independent_confirmation_only':True,'base_pretraining_overlap_unknown':True})
    atomic_json(reports/'data_status.json',{'utc':now(),'stage':'completed_data_only','groups':400,'clean':400,'noisy':800,
        'model_calls':0,'manifest_sha256':digest_file(reports/'confirmation_manifest.json')})
    print('V16 independent data sealed; zero model calls',flush=True)


if __name__=='__main__':main()
