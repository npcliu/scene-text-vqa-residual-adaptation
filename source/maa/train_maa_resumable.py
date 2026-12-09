"""Official MAA objective with audited data order and local recovery checkpoints.

The original maa/train_maa.py remains unchanged. This entry is validated on the
real smoke dataset before use for full training. Deterministic epoch permutations
are recorded; they need not match the original unrecorded RandomSampler sequence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_scheduler

from .checkpoint import extract_maa_adapter_state, save_maa_adapter_state
from .dataset import PairedDegradedImageDataset, paired_image_collate_fn
from .image_processing import explicit_rgb_layout
from .modeling import prepare_maa_model
from .resume_state import (FixedOrderBatchSampler, atomic_checkpoint, capture_rng,
                           load_trusted_checkpoint, restore_rng)
from .train_maa import (TokenDiscriminator, adversarial_loss, build_logger, evaluate_l2,
                        feature_distillation_loss, module_dtype, project_tokens_chunked,
                        set_random_seed)


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model_name_or_path',required=True)
    p.add_argument('--dataset_path',required=True)
    p.add_argument('--output_dir',default='./checkpoints/maa')
    integers={'kernel_size':3,'num_epochs':1,'batch_size':32,'eval_batch_size':32,
              'discriminator_hidden_dim':2048,'discriminator_num_blocks':5,
              'gradient_accumulation_steps':1,'seed':42,'num_workers':8,
              'logging_steps':20,'token_chunk_size':0,'checkpoint_steps':20,
              'stop_after_updates':0}
    floats={'learning_rate':5e-5,'discriminator_learning_rate':1e-6,'adversarial_weight':0.1,
            'weight_decay':0.,'warmup_ratio':0.05,'validation_split_ratio':0.05,'grad_clip':1.}
    for key,value in integers.items():p.add_argument('--'+key,type=int,default=value)
    for key,value in floats.items():p.add_argument('--'+key,type=float,default=value)
    p.add_argument('--lr_scheduler_type',default='cosine')
    p.add_argument('--disable_amp',action='store_true')
    p.add_argument('--resume_from_checkpoint')
    p.add_argument('--vision_only',action='store_true')
    return p.parse_args()


def write_json(path,value):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def strict_collate(batch):
    if any(item is None for item in batch):
        raise RuntimeError('Image decoding/processing failed; refusing to silently skip data')
    return paired_image_collate_fn(batch)


def make_dataset(args,processor,output):
    dataset=PairedDegradedImageDataset(args.dataset_path,processor)
    manifest=output/'dataset_manifest.jsonl'
    if args.resume_from_checkpoint:
        recorded=[json.loads(line) for line in manifest.read_text().splitlines()]
        identity=lambda row:(row['source'],row['ref_path'],row['dis_path'],row['version'])
        if {identity(x) for x in recorded}!={identity(x) for x in dataset.samples}:
            raise RuntimeError('Dataset membership changed since checkpoint')
        if len(recorded)!=len(dataset.samples):raise RuntimeError('Dataset pair count changed')
        dataset.samples=recorded
    else:
        with manifest.open('w') as stream:
            for sample in dataset.samples:stream.write(json.dumps(sample,sort_keys=True)+'\n')
    fingerprint=hashlib.sha256(manifest.read_bytes()).hexdigest()
    val_count=max(1,int(len(dataset)*args.validation_split_ratio))
    if val_count>=len(dataset):raise ValueError('Need at least one training pair')
    train,val=torch.utils.data.random_split(dataset,[len(dataset)-val_count,val_count],
                                           generator=torch.Generator().manual_seed(args.seed))
    train_refs={(dataset.samples[i]['source'],dataset.samples[i]['ref_path']) for i in train.indices}
    val_refs={(dataset.samples[i]['source'],dataset.samples[i]['ref_path']) for i in val.indices}
    split={'seed':args.seed,'validation_split_ratio':args.validation_split_ratio,
           'strategy':'official random_split over pairs','dataset_manifest_sha256':fingerprint,
           'train_indices':train.indices,'validation_indices':val.indices,
           'train_pairs':len(train),'validation_pairs':len(val),
           'shared_reference_images_train_val':len(train_refs & val_refs),
           'warning':'Pair-level validation is not an independent external test.'}
    if args.resume_from_checkpoint:
        old=json.loads((output/'data_split.json').read_text())
        if split!=old:raise RuntimeError('Split changed since checkpoint')
    else:write_json(output/'data_split.json',split)
    return dataset,train,val,fingerprint


def verify_adapter_state(model,state):
    expected=extract_maa_adapter_state(model)
    if set(expected)!=set(state):raise RuntimeError('Resume adapter keys differ from this model')
    for key in expected:
        if expected[key].shape!=state[key].shape:raise RuntimeError('Resume shape mismatch: '+key)
    result=model.load_state_dict(state,strict=False)
    if result.unexpected_keys:raise RuntimeError(str(result.unexpected_keys))


def retain_committed_metrics(output,global_step,completed_epochs):
    for name,key,limit in [('metrics.jsonl','global_step',global_step),
                           ('epochs.jsonl','completed_epoch',completed_epochs)]:
        path=output/name
        if not path.exists():continue
        previous=output/(path.stem+f'.before_resume_{time.time_ns()}.jsonl')
        path.rename(previous)  # Preserve all pre-crash records for audit.
        retained={}
        for line in previous.read_text().splitlines():
            try:record=json.loads(line)
            except json.JSONDecodeError:continue
            if record[key]<=limit:retained[record[key]]=record
        with path.open('w') as stream:
            for index in sorted(retained):stream.write(json.dumps(retained[index])+'\n')


def main(args):
    output=Path(args.output_dir).resolve()
    output.mkdir(parents=True,exist_ok=True)
    if not args.resume_from_checkpoint and (output/'train_config.json').exists():
        raise RuntimeError('Run already exists: resume it or select a new output directory')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    set_random_seed(args.seed)
    # The official seed helper enables cuDNN benchmarking. Kernel selection and
    # nondeterministic backward reductions can differ before any interruption.
    # Use reproducible kernels for this separately implemented recovery trainer.
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    np.random.seed(args.seed)
    logger=build_logger(str(output))
    logger.info('Resumable MAA arguments: %s',vars(args))
    if not torch.cuda.is_available():raise RuntimeError('This reproduction requires CUDA')
    device='cuda'
    torch.cuda.reset_peak_memory_stats()
    prepare=prepare_maa_model
    if args.vision_only:
        from .modeling_visiononly import prepare_maa_visiononly_model
        prepare=prepare_maa_visiononly_model
    model,_,processor,teacher=prepare(args.model_name_or_path,kernel_size=args.kernel_size,
                                     trainable=True,with_teacher=True)
    processor=explicit_rgb_layout(processor)
    model.to(device);teacher.to(device);teacher.eval()
    projector=model.get_model().mm_projector
    projector_dtype=module_dtype(projector)
    discriminator=TokenDiscriminator(input_dim=int(model.get_model().config.hidden_size),
        hidden_dim=args.discriminator_hidden_dim,num_res_blocks=args.discriminator_num_blocks).to(device)
    named=[(name,param) for name,param in model.named_parameters() if param.requires_grad]
    if not named or any('.maa_adapter.' not in name for name,_ in named):
        raise RuntimeError('Unexpected trainable base-model parameters')
    if any(param.requires_grad for param in teacher.parameters()):
        raise RuntimeError('Teacher must be frozen')
    parameters=[param for _,param in named]
    dataset,train,val,fingerprint=make_dataset(args,processor,output)
    epoch_batches=math.ceil(len(train)/args.batch_size)
    updates_per_epoch=math.ceil(epoch_batches/args.gradient_accumulation_steps)
    total_steps=updates_per_epoch*args.num_epochs
    optimizer_a=AdamW(parameters,lr=args.learning_rate,weight_decay=args.weight_decay)
    optimizer_d=AdamW(discriminator.parameters(),lr=args.discriminator_learning_rate,
                     weight_decay=args.weight_decay)
    scheduler=get_scheduler(args.lr_scheduler_type,optimizer_a,
        num_warmup_steps=int(total_steps*args.warmup_ratio),num_training_steps=total_steps)
    use_amp=not args.disable_amp
    amp_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler=torch.amp.GradScaler('cuda',enabled=use_amp)
    def autocast():return torch.autocast('cuda',dtype=amp_dtype,enabled=use_amp)
    eval_loader=DataLoader(val,batch_size=args.eval_batch_size,num_workers=args.num_workers,
        collate_fn=strict_collate,pin_memory=True,generator=torch.Generator().manual_seed(args.seed+20000))
    config=vars(args).copy()
    config.update(dataset_manifest_sha256=fingerprint,train_pairs=len(train),validation_pairs=len(val),
        updates_per_epoch=updates_per_epoch,total_optimizer_updates=total_steps,
        amp_dtype=str(amp_dtype) if use_amp else 'disabled',
        trainable_adapter_parameters=sum(p.numel() for p in parameters),
        discriminator_parameters=sum(p.numel() for p in discriminator.parameters()),
        effective_batch_size=args.batch_size*args.gradient_accumulation_steps,
        gpu_count=1,
        deterministic_algorithms=True,cudnn_benchmark=False,cudnn_deterministic=True,
        cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'],
        image_processing_layout='Explicit channels_last for RGB PIL inputs; official processor settings unchanged',
        shuffle_strategy='saved torch.randperm with seed+epoch; differs from unrecorded official sampler draws',
        recovery_scope='optimizer boundaries; deterministic official image processor, recorded sample order')
    epoch,cursor,global_step,processed_pairs=0,0,0,0
    best_val=None
    epoch_totals={'l2':0.,'adv':0.,'discriminator':0.,'batches':0}
    saved_order=None
    if args.resume_from_checkpoint:
        state=load_trusted_checkpoint(args.resume_from_checkpoint,output)
        mutable={'resume_from_checkpoint','stop_after_updates','logging_steps','checkpoint_steps','num_workers'}
        for key,value in state['config'].items():
            if key not in mutable and config.get(key)!=value:
                raise RuntimeError(f'Resume configuration differs: {key}')
        verify_adapter_state(model,state['adapter'])
        discriminator.load_state_dict(state['discriminator'],strict=True)
        optimizer_a.load_state_dict(state['optimizer_adapter'])
        optimizer_d.load_state_dict(state['optimizer_discriminator'])
        scheduler.load_state_dict(state['scheduler']);scaler.load_state_dict(state['grad_scaler'])
        epoch,cursor,global_step,processed_pairs=(state[k] for k in
            ('epoch','completed_batches','global_step','processed_pairs'))
        best_val=state['best_val_l2'];epoch_totals=state['epoch_totals'];saved_order=state['sampler_order']
        retain_committed_metrics(output,global_step,epoch)
        restore_rng(state['rng'])
        previous=output/f'train_config.before_resume_{time.time_ns()}.json'
        previous.write_bytes((output/'train_config.json').read_bytes())
        write_json(output/'train_config.json',config)
        logger.info('Restored epoch=%d completed_batches=%d global_step=%d LR=%s',
                    epoch,cursor,global_step,scheduler.get_last_lr())
    else:write_json(output/'train_config.json',config)
    return train_loop(args,output,logger,model,teacher,projector,projector_dtype,discriminator,
                      parameters,train,eval_loader,optimizer_a,optimizer_d,scheduler,scaler,
                      autocast,config,epoch,cursor,global_step,processed_pairs,best_val,
                      epoch_totals,saved_order)


def train_loop(args,output,logger,model,teacher,projector,projector_dtype,discriminator,
               parameters,train,eval_loader,optimizer_a,optimizer_d,scheduler,scaler,
               autocast,config,epoch,cursor,global_step,processed_pairs,best_val,
               epoch_totals,saved_order):
    started=time.monotonic()
    stop_requested=False
    latest_losses=None
    epoch_batches=math.ceil(len(train)/args.batch_size)
    total_steps=config['total_optimizer_updates']
    def request_stop(number,frame):
        nonlocal stop_requested
        stop_requested=True
        logger.warning('Signal %d: will checkpoint at the next optimizer boundary',number)
    signal.signal(signal.SIGTERM,request_stop)
    signal.signal(signal.SIGINT,request_stop)
    def progress(status,current_epoch):
        record={'status':status,'training_started':True,'completed_epochs':current_epoch,
            'global_optimizer_step':global_step,'optimizer_steps':global_step,
            'planned_optimizer_steps':total_steps,'processed_training_pairs':processed_pairs,
            'train_pairs_per_epoch':len(train),'validation_pairs':config['validation_pairs'],
            'best_val_l2':best_val,'latest_losses':latest_losses,'lr':scheduler.get_last_lr()[0],
            'torch_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
            'torch_peak_reserved_bytes':torch.cuda.max_memory_reserved(),
            'this_process_training_seconds':time.monotonic()-started,
            'recovery_scope':config['recovery_scope']}
        write_json(output/'training_summary.json',record)
    def checkpoint(current_epoch,completed_batches,order,totals):
        payload={'config':config,'adapter':{k:v.detach().cpu() for k,v in extract_maa_adapter_state(model).items()},
            'discriminator':{k:v.detach().cpu() for k,v in discriminator.state_dict().items()},
            'optimizer_adapter':optimizer_a.state_dict(),'optimizer_discriminator':optimizer_d.state_dict(),
            'scheduler':scheduler.state_dict(),'grad_scaler':scaler.state_dict(),'rng':capture_rng(),
            'epoch':current_epoch,'completed_batches':completed_batches,'global_step':global_step,
            'processed_pairs':processed_pairs,'sampler_order':order,'epoch_totals':totals,
            'best_val_l2':best_val}
        meta=atomic_checkpoint(payload,output/'resume_state.pt')
        logger.info('Checkpoint epoch=%d cursor=%d global_step=%d sha256=%s',
                    current_epoch,completed_batches,global_step,meta['sha256'])
    optimizer_a.zero_grad(set_to_none=True)
    optimizer_d.zero_grad(set_to_none=True)
    progress('running',epoch)
    for e in range(epoch,args.num_epochs):
        model.train();teacher.eval();discriminator.train()
        order=(saved_order if e==epoch and saved_order is not None else
               torch.randperm(len(train),generator=torch.Generator().manual_seed(args.seed+e)).tolist())
        if sorted(order)!=list(range(len(train))):raise RuntimeError('Invalid saved sampler permutation')
        sampler=FixedOrderBatchSampler(order,args.batch_size,cursor)
        loader=DataLoader(train,batch_sampler=sampler,num_workers=args.num_workers,
            collate_fn=strict_collate,pin_memory=True,
            generator=torch.Generator().manual_seed(args.seed+10000+e))
        logger.info('Epoch %d/%d; completed_batches=%d/%d',e+1,args.num_epochs,cursor,epoch_batches)
        window={'l2':0.,'adv':0.,'discriminator':0.,'batches':0,'pairs':0}
        sample_order_hash=hashlib.sha256()
        update_started=time.monotonic()
        for relative,batch in enumerate(loader):
            step=cursor+relative
            degraded=batch['degraded_pixel_values'].to('cuda',non_blocking=True)
            clean=batch['clean_pixel_values'].to('cuda',non_blocking=True)
            with autocast():
                with torch.no_grad():
                    teacher_out=teacher.maa_forward(clean,output_hidden_states=False)
                    clean_features=project_tokens_chunked(projector,
                        teacher_out.last_hidden_state[:,1:,:],projector_dtype,args.token_chunk_size)
                student_out=model.get_vision_tower().maa_forward(degraded,output_hidden_states=False)
                corrected=project_tokens_chunked(projector,student_out.last_hidden_state[:,1:,:],
                                                  projector_dtype,args.token_chunk_size)
                loss_d=0.5*(adversarial_loss(discriminator(clean_features.detach()),1.)+
                            adversarial_loss(discriminator(corrected.detach()),0.))
            if not torch.isfinite(loss_d):raise FloatingPointError('Non-finite discriminator loss')
            scaler.scale(loss_d/args.gradient_accumulation_steps).backward()
            for parameter in discriminator.parameters():parameter.requires_grad=False
            try:
                with autocast():
                    loss_adv=adversarial_loss(discriminator(corrected),1.)
                    loss_l2=feature_distillation_loss(corrected,clean_features)
                    loss_a=loss_l2+args.adversarial_weight*loss_adv
                if not torch.isfinite(loss_a):raise FloatingPointError('Non-finite adapter loss')
                scaler.scale(loss_a/args.gradient_accumulation_steps).backward()
            finally:
                for parameter in discriminator.parameters():parameter.requires_grad=True
            losses={'l2':float(loss_l2.detach()),'adv':float(loss_adv.detach()),
                    'discriminator':float(loss_d.detach())}
            for key,value in losses.items():
                epoch_totals[key]+=value;window[key]+=value
            epoch_totals['batches']+=1;window['batches']+=1
            pairs=int(degraded.shape[0]);processed_pairs+=pairs;window['pairs']+=pairs
            for reference,degradation in zip(batch['ref_path'],batch['dis_path']):
                sample_order_hash.update((json.dumps([reference,degradation])+'\n').encode())
            should_step=(step+1)%args.gradient_accumulation_steps==0 or step+1==epoch_batches
            if not should_step:continue
            scaler.unscale_(optimizer_a);scaler.unscale_(optimizer_d)
            clip=args.grad_clip if args.grad_clip>0 else float('inf')
            norm_a=torch.nn.utils.clip_grad_norm_(parameters,clip,error_if_nonfinite=True)
            norm_d=torch.nn.utils.clip_grad_norm_(discriminator.parameters(),clip,error_if_nonfinite=True)
            if global_step==0 and (float(norm_a)==0 or float(norm_d)==0):
                raise RuntimeError('Adapter/discriminator gradients must be nonzero on first update')
            scaler.step(optimizer_a);scaler.step(optimizer_d);scaler.update();scheduler.step()
            optimizer_a.zero_grad(set_to_none=True);optimizer_d.zero_grad(set_to_none=True)
            global_step+=1
            latest_losses={k:window[k]/window['batches'] for k in losses}
            metric={'epoch':e,'completed_batches':step+1,'global_step':global_step,
                'processed_pairs':processed_pairs,'lr':scheduler.get_last_lr()[0],**latest_losses,
                'adapter_grad_norm':float(norm_a),'discriminator_grad_norm':float(norm_d),
                'update_pairs':window['pairs'],'update_seconds':time.monotonic()-update_started,
                'sample_order_sha256':sample_order_hash.hexdigest(),
                'torch_peak_allocated_bytes':torch.cuda.max_memory_allocated()}
            with (output/'metrics.jsonl').open('a') as stream:stream.write(json.dumps(metric)+'\n')
            if args.logging_steps>0 and global_step%args.logging_steps==0:
                logger.info('Step %d/%d L2=%.6f Adv=%.6f D=%.6f LR=%.3e samples=%d',
                    global_step,total_steps,latest_losses['l2'],latest_losses['adv'],
                    latest_losses['discriminator'],metric['lr'],processed_pairs)
            progress('running',e)
            controlled_stop=args.stop_after_updates>0 and global_step>=args.stop_after_updates
            if stop_requested or controlled_stop or (args.checkpoint_steps>0 and global_step%args.checkpoint_steps==0):
                checkpoint(e,step+1,order,epoch_totals)
            if stop_requested or controlled_stop:
                progress('interrupted_checkpoint_saved',e)
                return 75
            window={'l2':0.,'adv':0.,'discriminator':0.,'batches':0,'pairs':0}
            sample_order_hash=hashlib.sha256()
            update_started=time.monotonic()
        val_l2=evaluate_l2(model,teacher,eval_loader,'cuda',projector,projector_dtype,
                          token_chunk_size=args.token_chunk_size,autocast_ctx=autocast)
        if not math.isfinite(val_l2):raise FloatingPointError('Non-finite validation loss')
        logger.info('Epoch %d validation L2=%.8f',e+1,val_l2)
        if best_val is None or val_l2<best_val:
            best_val=val_l2
            save_maa_adapter_state(model,str(output/'best_adapter.pth'))
        save_maa_adapter_state(model,str(output/'last_adapter.pth'))
        torch.save(discriminator.state_dict(),output/'last_discriminator.pth')
        epoch_record={'completed_epoch':e+1,'global_step':global_step,'val_l2':val_l2,
            'training_mean':{k:epoch_totals[k]/epoch_totals['batches'] for k in ('l2','adv','discriminator')},
            'processed_pairs':processed_pairs}
        with (output/'epochs.jsonl').open('a') as stream:stream.write(json.dumps(epoch_record)+'\n')
        epoch_totals={'l2':0.,'adv':0.,'discriminator':0.,'batches':0}
        checkpoint(e+1,0,None,epoch_totals)
        progress('running',e+1)
        cursor=0;saved_order=None
    if global_step!=total_steps:raise RuntimeError('Optimizer update count does not match full dataset plan')
    if processed_pairs!=len(train)*args.num_epochs:raise RuntimeError('Processed training pair count is incorrect')
    progress('completed',args.num_epochs)
    logger.info('Training finished: epochs=%d global_step=%d processed_pairs=%d',
                args.num_epochs,global_step,processed_pairs)
    return 0


if __name__=='__main__':
    raise SystemExit(main(parse_args()))
