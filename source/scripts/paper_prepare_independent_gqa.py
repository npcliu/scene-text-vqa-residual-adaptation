#!/usr/bin/env python3
"""Prepare genuinely official-val confirmation data; never loads a model."""
from collections import Counter,defaultdict,OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from maa.remote_zip import OfficialZip
from maa.research_data import BKTree,image_signature,corrupt
from maa.research_runtime import ResearchRun,STORAGE,atomic_json,digest_file,now


NAME='independent_gqa_val_20261022'


def h(value):return hashlib.sha256(value.encode()).hexdigest()


def main():
    run=ResearchRun();reports=Path('/home/MAA/reports/independent_multibench_20261022/gqa');reports.mkdir(exist_ok=True)
    data=reports/'data';data.mkdir(exist_ok=True)
    annotation=STORAGE/'data/gqa/val_balanced_questions.json'
    source=Path(run.config['data_manifest_directory'])/'joint_image_groups.json'
    protocol={'created_utc':now(),'source_annotation':'official GQA v1.2 balanced validation',
        'annotation_sha256':digest_file(annotation),'existing_joint_signatures_sha256':digest_file(source),
        'target_groups':200,'candidate_images':320,'questions_per_group':1,
        'noisy_conditions_per_question':2,'clean_conditions_per_question':1,
        'corruptions':'uniform four families times three existing severities; deterministic round robin over hash-sorted questions',
        'image_rank':"sha256('independent_paper_image_s42:'+image_id)",
        'question_rank':"sha256('independent_paper_question_s42:'+question_id)",
        'exclusion':'all previous training/reference and research QA image signatures; exact RGB+size and same R2 perceptual criterion',
        'old_module_training_used':False,'new_model_calls':0,'future_evaluation_protocol_not_yet_opened':True,
        'download_uncompressed_image_budget_bytes':256*1024**2,
        'base_pretraining_overlap_unknown':True,'driver_sha256':digest_file(Path(__file__))}
    pp=reports/'data_protocol.json'
    if pp.exists():
        old=json.loads(pp.read_text())
        assert {k:v for k,v in old.items() if k!='created_utc'}=={k:v for k,v in protocol.items() if k!='created_utc'}
    else:atomic_json(pp,protocol)
    if (reports/'manifest.json').exists():print('Official validation manifest already complete; no model outputs opened.',flush=True);return
    run.resource_check(512*1024**2)
    selection_path=reports/'candidate_selection.json'
    if selection_path.exists():selection=json.loads(selection_path.read_text())
    else:
        questions=json.loads(annotation.read_text());groups=defaultdict(list)
        for qid,q in questions.items():
            if q.get('isBalanced',True) and q.get('answer') is not None:groups[str(q['imageId'])].append(qid)
        old_manifest=json.loads((run.reports/'official_gqa_val_confirmation_s42/manifest.json').read_text())
        excluded_ids={str(g['image_id']) for g in old_manifest['groups']}
        chosen=sorted((i for i,v in groups.items() if len(v)>=1 and i not in excluded_ids),key=lambda i:h('independent_paper_image_s42:'+i))[:320]
        selection=[]
        for image_id in chosen:
            qids=sorted(groups[image_id],key=lambda q:h('independent_paper_question_s42:'+q))[:1]
            selection.append({'image_id':image_id,'questions':[dict(question_id=q,question=questions[q]['question'],
                answer=questions[q]['answer'],types=questions[q].get('types',{})) for q in qids]})
        atomic_json(selection_path,selection)
    status_path=reports/'data_only_status.json'
    atomic_json(status_path,{'utc':now(),'stage':'official_image_archive_index','new_model_calls':0})
    archive=OfficialZip('https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip')
    total=sum(archive.zip.getinfo('images/'+s['image_id']+'.jpg').file_size for s in selection)
    assert total<512*1024**2
    run.resource_check(total+64*1024**2)
    records=[]
    def download(s):
        path=data/'images'/(s['image_id']+'.jpg')
        r=archive.extract_member('images/'+s['image_id']+'.jpg',path)
        return dict(r,path=str(path),sha256=digest_file(path),image_id=s['image_id'])
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,r in enumerate(pool.map(download,selection)):
            records.append(r)
            if i%8==0 or i+1==len(selection):
                atomic_json(status_path,{'utc':now(),'stage':'official_image_download','completed':i+1,
                    'total':len(selection),'selected_uncompressed_bytes':total,'source':archive.reader.metadata(),'new_model_calls':0})
                print(f'official-val images {i+1}/{len(selection)}',flush=True)
    atomic_json(reports/'image_sources.json',{'source':archive.reader.metadata(),'images':records})
    prior=json.loads(source.read_text())['signatures']
    for filename in ['v16_task_supervision_confirmation/confirmation_manifest.json','v13_local_repair_val_confirmation_s42/manifest.json']:
        previous=run.reports/filename
        if previous.exists():
            prior.extend(image_signature(c['image_path']) for c in json.loads(previous.read_text()).get('clean',[]))
    prior.extend(g['signature'] for g in json.loads((run.reports/'official_gqa_val_confirmation_s42/manifest.json').read_text())['groups'])
    exact=set();tree=BKTree();by_hash=defaultdict(list);thumbs=OrderedDict()
    def add(s):
        exact.add((tuple(s['size']),s['rgb_sha256']))
        value=int(s['ahash64'],16);tree.add(value);by_hash[value].append(s)
    def thumb(s):
        path=s['path']
        if path not in thumbs:
            with Image.open(path) as im:thumbs[path]=np.asarray(im.convert('RGB').resize((32,32),Image.Resampling.LANCZOS),dtype=np.float32)
            if len(thumbs)>1024:thumbs.popitem(last=False)
        else:thumbs.move_to_end(path)
        return thumbs[path]
    for s in prior:
        if all(k in s for k in ['size','rgb_sha256','ahash64']):add(s)
    accepted=[];rejected=[]
    for i,sample in enumerate(selection):
        path=data/'images'/(sample['image_id']+'.jpg');signature=image_signature(path)
        key=(tuple(signature['size']),signature['rgb_sha256']);reason=None
        if key in exact:reason='exact_RGB_duplicate'
        else:
            w,hh=signature['size']
            for candidate in tree.query(int(signature['ahash64'],16),radius=4):
                for old in by_hash[candidate]:
                    ow,oh=old['size']
                    if abs((w/hh)/(ow/oh)-1)>.01:continue
                    if float(np.square(thumb(signature)-thumb(old)).mean())<=64:
                        reason='perceptual_near_duplicate';break
                if reason:break
        if reason:rejected.append({'image_id':sample['image_id'],'reason':reason})
        else:
            group_id=h(str(signature['size'])+':'+signature['rgb_sha256'])[:24]
            accepted.append(dict(sample,image_path=str(path),group_id=group_id,signature=signature));add(signature)
        if i%16==0:
            atomic_json(status_path,{'utc':now(),'stage':'independent_image_group_audit','processed':i+1,
                'accepted':len(accepted),'rejected':len(rejected),'new_model_calls':0})
        if len(accepted)==200:break
    assert len(accepted)==200,'Not enough independent groups; extend deterministic source candidates before evaluation'
    qa=[]
    for image in accepted:
        for q in image['questions']:
            qa.append(dict(q,image_id=image['image_id'],image_path=image['image_path'],group_id=image['group_id'],
                role='future_official_val_confirmation_only'))
    qa.sort(key=lambda q:h('independent_paper_condition_order:'+q['question_id']))
    cells=[(name,severity) for name in ['gaussian_noise','gaussian_blur','jpeg','brightness'] for severity in [1,2,3]]
    noisy=[];clean=[]
    for index,q in enumerate(qa):
        image=Image.open(q['image_path']).convert('RGB')
        clean.append(dict(q,condition_id='newgqa_'+q['question_id']+'_clean',corruption={'name':'clean'},rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest()))
        for j in [0,1]:
            name,severity=cells[(2*index+j)%len(cells)]
            recipe={'name':name,'severity':severity,'seed':int(h('independent_paper_noise_s42:'+q['question_id']+':'+str(j))[:8],16)}
            noisy.append(dict(q,condition_id='newgqa_'+q['question_id']+'_'+str(j),corruption=recipe,
                corrupted_rgb_sha256=hashlib.sha256(corrupt(image,recipe).tobytes()).hexdigest()))
    manifest={'official_split':'val_balanced_questions.json','groups':accepted,'clean':clean,'noisy':noisy,
        'excluded_duplicates':rejected,'new_model_calls':0,'selection_uses_model_outputs':False,
        'future_prediction_directory_opened':False,'base_pretraining_overlap_unknown':True}
    atomic_json(reports/'manifest.json',manifest)
    atomic_json(status_path,{'utc':now(),'stage':'completed_data_only','image_groups':len(accepted),
        'clean_questions':len(clean),'noisy_conditions':len(noisy),'downloaded_selected_image_bytes':total,
        'rejected_duplicates':len(rejected),'new_model_calls':0,'manifest_sha256':digest_file(reports/'manifest.json')})
    (reports/'README.md').write_text('# 官方 GQA 验证划分：未来确认数据\n\n200 个独立图像组、200 道问题、400 条均衡退化与 200 条干净条件。只准备数据，没有加载模型或生成任何答案。\n\n数据已排除旧 MAA 参考和研究图像的精确/确认近重复。基础模型的历史预训练重叠仍未知。评估协议和待比较权重需要在产生预测之前固定；此文件不授权用这些答案调参。\n')
    print(json.dumps(json.loads(status_path.read_text()),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
