import os, sys
os.makedirs('./models/checkpoints/students', exist_ok=True)
import copy as copy_mod

import argparse
import json
import warnings
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm
from pathlib import Path
from shutil import copy
from natsort import natsorted

from utils.loss_fn import ClassroomLoss
from utils.ga import EnsembleWeightGA
from utils.evaluation import calculate_tDCF_EER
from utils.utilities import TeacherTrainCache, ClassroomCache, get_model, get_loader, create_optimizer, GS, collect_log_probs, cache_anchor_log_probs, teacher_cache_dir, load_anchor_cache, bad_anchors
from utils.utilities import str_to_bool, set_seed, epoch_seed, reseed_loader
from utils.utilities import resume_payload, find_resume_run, build_train_state, save_resume_state, load_resume_state, restore_train_state
from data_utils.ASVspoof2019 import genSpoof_list

warnings.filterwarnings('ignore', category=FutureWarning)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

def main(args: argparse.Namespace) -> None:

    # Load students' configurations
    with open(args.config, 'r') as f:
        config = json.loads(f.read())

    with open(args.teacher_config, 'r') as f:
        teacher_config = json.loads(f.read())

    config_raw = copy_mod.deepcopy(config)

    model_config = {}
    optim_config = {}
    track = config['track']
    assert track in ['LA', 'PA', 'DF'], 'Invalid track given'
    for i in range(5):
        s = f'student{i+1}'
        model_config[s] = config[s]['model_config']
        optim_config[s] = config[s]['optim_config']
        optim_config[s]['epochs'] = config['num_epochs']

    seed = args.seed
    set_seed(args.seed)

    # Initialize paths
    output_dir = Path(args.output_dir)
    database_path = Path(config['database_path'])
    teacher_chkps_path = Path(config['teacher']['checkpoints_path'])
    prefix_la_2019 = f'ASVspoof2019.LA'
    dev_trial_path = (database_path /
                      f"ASVspoof2019_LA_cm_protocols/{prefix_la_2019}.cm.dev.trl.txt")
    eval_trial_path = (database_path /
                       f"ASVspoof2019_LA_cm_protocols/{prefix_la_2019}.cm.eval.trl.txt")

    teacher_chkps = []
    for file in natsorted(teacher_chkps_path.iterdir()):
        if file.is_file():
            teacher_chkps.append(str(file))
    assert len(teacher_chkps) > 0, "No teacher checkpoints found."

    # Model related paths
    model_tag = '{}_{}_ep{}_bs{}'.format(
        track,
        os.path.splitext(os.path.basename(args.config))[0],
        config['num_epochs'], config['batch_size']
    )

    if args.fixed_teacher:
        model_tag = model_tag + "_fixedT"
    if args.comment:
        model_tag = model_tag + f"_{args.comment}"
    model_tag = output_dir / model_tag

    # Resume training
    payload = resume_payload(config_raw, teacher_config, seed, teacher_chkps)
    if args.fixed_teacher:
        payload['fixed_teacher'] = True
    resume_state = None
    start_epoch = 0
    if args.resume:
        match, closest = find_resume_run(output_dir, payload)
        if match is None:
            msg = 'No previous run matches the current configuration.'
            if closest is not None:
                msg += f' Closest run: {closest[0]} (differs in: {", ".join(closest[1])})'
            sys.exit(msg)
        model_tag = match[0]
        resume_state = load_resume_state(model_tag)
        start_epoch = resume_state['epoch'] + 1
        print(f'Resuming {model_tag} from epoch {start_epoch}')

    model_save_path = model_tag / 'weights'
    ens_weight_save_path = model_tag / 'ens_weights'
    eval_score_path = model_tag / config['eval_output']
    writer = SummaryWriter(model_tag, purge_step=start_epoch if resume_state is not None else None)

    for path in [model_tag, model_save_path, ens_weight_save_path]:
        try:
            os.makedirs(path, exist_ok=True)
        except OSError as e:
            print(f"Error creating directory {path}: {e}")
    copy(args.config, model_tag / 'config.conf')

    print(f'Device: {device}')
    print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU')

    # Models and DataLoaders
    print('--Teacher params count--')
    teacher = get_model(teacher_config['model_config'], 'Teacher', device)
    print('--Students params count--')
    students = [get_model(model_config[s], 'Student', device) for s in model_config.keys()]
    train_dl, dev_dl, eval_dl = get_loader(
        database_path, args.seed, config,
        rawboost_algo=[1, 3, 4, 5, 6, 7],
        # rawboost_algo=5, # baseline
        rawboost_proba=0.6
    )

    # Evaluates pretrained checkpoints
    if args.eval:
        if args.ens_weight_path:
            ens_weight = torch.load(args.ens_weight_path)
        else:
            ens_weight = torch.full((len(model_config),), 1 / len(model_config))

        for i, s in enumerate(students):
            s.load_state_dict(
                torch.load(config[list(model_config.keys())[i]]['model_path'], map_location=device)
            )
            print(f'Model Student-{i+1} loaded : {config[list(model_config.keys())[i]]['model_path']}')
        print('Start evaluation...')
        produce_evaluation_file(eval_dl, students, device,
                                ens_weight, eval_score_path, eval_trial_path)
        calculate_tDCF_EER(cm_scores_file=eval_score_path,
                           asv_score_file=database_path / config['asv_eval_score_path'],
                           output_file=model_tag / 't-DCF_EER.txt')
        print('DONE.')
        sys.exit(0)

    # Optim and Scheduler
    optimizers, schedulers = [], []
    for s, m in zip(model_config.keys(), students):
        optim_config[s]['steps_per_epoch'] = len(train_dl)
        o, sc = create_optimizer(list(m.parameters()), optim_config[s])
        optimizers.append(o)
        schedulers.append(sc)

    best_dev_eer = 100.
    best_epoch = None
    best_eval_eer = 100.
    best_dev_tdcf = 0.05
    best_eval_tdcf = 1.
    f_log = open(model_tag / 'metric_log.txt', 'a')
    f_log.write('=' * 5 + '\n')

    metric_path = model_tag / 'metrics'
    os.makedirs(metric_path, exist_ok=True)

    # Validation set (different from Dev set) -> Used for RCO a.k.a. Greedy Search
    val_idx = torch.randperm(len(dev_dl.dataset), generator=torch.Generator().manual_seed(args.seed))[:1000].tolist()
    val_dl = DataLoader(Subset(dev_dl.dataset, val_idx), batch_size=dev_dl.batch_size, shuffle=False)
    current_index = -1
    threshold = config['teacher'].get('threshold', 0.8)
    t_cache_dir = teacher_cache_dir(seed, train_dl, teacher_config, teacher_chkps)
    anchor_cache = args.teacher_anchor_cache or t_cache_dir / f'anchor_n{len(val_idx)}.pth'

    # Choosing FixedT or RCO setting
    if args.fixed_teacher:
        current_index = len(teacher_chkps) - 1
        teacher.load_state_dict(torch.load(teacher_chkps[current_index], map_location=device))
        teacher.eval()
        tqdm.write(f'Fixed teacher: {os.path.basename(teacher_chkps[current_index])} (GS disabled)')
    elif os.path.isfile(anchor_cache):
        anchor_log_p = load_anchor_cache(anchor_cache, val_idx, teacher_chkps)
        tqdm.write(f'Loaded teacher anchor cache: {anchor_cache}')
    else:
        anchor_log_p = cache_anchor_log_probs(teacher, teacher_chkps, val_dl, anchor_cache, seed, val_idx, device)
        tqdm.write(f'Saved teacher anchor cache: {anchor_cache}')

    # Skip bad anchors to avoid getting stuck
    bad = None
    if not args.fixed_teacher:
        d_meta_dev, _ = genSpoof_list(dev_trial_path, is_train=False, is_eval=False)
        val_labels = torch.tensor([d_meta_dev[dev_dl.dataset.list_IDs[i]] for i in val_idx])
        bad = bad_anchors(anchor_log_p, val_labels)
        tqdm.write(f'Bad teacher anchors (skipped by GS): {bad.nonzero().flatten().tolist()}')

    criterion = ClassroomLoss(weight=torch.tensor([0.1, 0.9])).to(device)
    cache = ClassroomCache(len(students), len(train_dl.dataset), n_classes=2)
    labels_all = torch.zeros(len(train_dl.dataset), dtype=torch.int64)
    ens_weight = torch.full((len(model_config),), 1 / len(model_config))
    ens_weight_hist = []
    n_phase = len(optim_config['student1']['alpha'])
    best_ens_weight = ens_weight

    no_improve = 0
    stopped_early = False
    max_patience = config.get('patience')

    STAGE_EPOCH_FRAC = [0.35, 0.70]
    RAMP_EPOCHS = 3
    MIN_STAGE_EPOCHS = 10
    stage, stage_start, ramp_from = 0, 0, None
    eff_hp = [{k: optim_config[s][k][0] for k in ('alpha', 'beta', 'lambda_')} for s in model_config]

    # Restore resume state
    if resume_state is not None:
        restore_train_state(resume_state, students, optimizers, schedulers, cache, labels_all, train_dl)
        current_index = resume_state['current_index']
        ens_weight = resume_state['ens_weight']
        ens_weight_hist = resume_state['ens_weight_hist']
        best_ens_weight = resume_state['best_ens_weight']
        best_dev_eer = resume_state['best']['dev_eer']
        best_epoch = resume_state['best'].get('epoch')
        best_dev_tdcf = resume_state['best']['dev_tdcf']
        best_eval_eer = resume_state['best']['eval_eer']
        best_eval_tdcf = resume_state['best']['eval_tdcf']
        no_improve = resume_state.get('no_improve', 0)
        stopped_early = max_patience is not None and no_improve >= max_patience

        st = resume_state.get('stage_state')
        if st is not None:
            stage, stage_start, ramp_from, eff_hp = st['stage'], st['stage_start'], st['ramp_from'], st['eff_hp']
        if stopped_early:
            start_epoch = config['num_epochs']
            print('Previous run had stopped early. Skipping to final evaluation.')
        if current_index >= 0:
            teacher.load_state_dict(torch.load(teacher_chkps[current_index], map_location=device))
            teacher.eval()
        del resume_state

    # Training
    for epoch in tqdm(range(start_epoch, config['num_epochs']), desc='Epoch', leave=True, position=0,
                      initial=start_epoch, total=config['num_epochs']):
        tqdm.write(f'Start training epoch {epoch:03d}')
        # RCO algorithm
        if current_index < len(teacher_chkps) - 1:
            new_index = min(
                GS(collect_log_probs(s, val_dl, device, desc=f'Collect student {k+1}\'s cache'), anchor_log_p, current_index, threshold, desc=f'GS Student {k+1}: ', bad=bad)
                for k, s in enumerate(students)
            )
            if new_index != current_index:
                current_index = new_index
                teacher.load_state_dict(torch.load(teacher_chkps[current_index], map_location=device))
                teacher.eval()
        
        tqdm.write(f'Teacher checkpoint index: {current_index}')
        e_seed = epoch_seed(seed, epoch)
        t_cache = TeacherTrainCache(
            t_cache_dir / f'train_ep{epoch:03d}_C{current_index}.pth',
            os.path.basename(teacher_chkps[current_index]),
            e_seed
        )
        tqdm.write(f'Teacher train cache: {t_cache.path.name} ({t_cache.n_cached}/{len(train_dl)} batches cached)')

        anchor_stage = min(n_phase - 1, current_index * n_phase // len(teacher_chkps))
        epoch_stage = min(n_phase - 1, sum(epoch >= f * config['num_epochs'] for f in STAGE_EPOCH_FRAC))
        anchor_step = stage + 1 if anchor_stage > stage and epoch - stage_start >= MIN_STAGE_EPOCHS else stage
        target_stage = min(n_phase - 1, max(stage, anchor_step, epoch_stage))
        if target_stage != stage:
            ramp_from = [dict(h) for h in eff_hp]
            stage, stage_start = target_stage, epoch
            no_improve = 0
        in_ramp = ramp_from is not None and epoch - stage_start < RAMP_EPOCHS
        r = min(1.0, (epoch - stage_start + 1) / RAMP_EPOCHS) if ramp_from is not None else 1.0
        tqdm.write(f'Stage {stage + 1} (anchor-based: {anchor_stage + 1}, epoch-based: {epoch_stage + 1}) | ramp {r:.2f}')
        writer.add_scalar('stage', stage + 1, epoch)
        epoch_losses = []
        epoch_parts = []

        for i, (s, m) in enumerate(tqdm(zip(model_config.keys(), students), total=len(students), desc='Students', leave=False, position=1)):
            oc = optim_config[s]
            eff_hp[i] = {
                k: oc[k][stage] if ramp_from is None else ramp_from[i][k] + (oc[k][stage] - ramp_from[i][k]) * r
                for k in ('alpha', 'beta', 'lambda_')
            }
            hp = dict(T=oc['T'], T_c=oc.get('T_c', oc['T']), gamma=oc['gamma'], **eff_hp[i])

            loss_s, parts_s = train_epoch(
                train_dl,
                m, i,
                teacher,
                cache,
                criterion,
                optimizers[i],
                device,
                schedulers[i],
                hp,
                ens_weight,
                labels_all,
                oc.get('scheduler'),
                t_cache,
                e_seed,
                record=(i == 0)
            )
            epoch_losses.append(loss_s) # (5,)
            epoch_parts.append(parts_s)

        # Genetic Algorithm to find best ensemble weight combination
        ga = EnsembleWeightGA(n_models=len(students))
        seen = cache.probs.sum(-1).gt(0).all(0)
        ens_weight = ga.evolve(cache.probs[:, seen].numpy(), labels_all[seen].numpy(), generations=50, patience=8)
        ens_weight_hist.append(ens_weight.copy())
        ens_loss = np.mean(epoch_losses)
        produce_evaluation_file(dev_dl, students, device, ens_weight,
                                metric_path / 'dev_score.txt', dev_trial_path)
        dev_eer, dev_tdcf = calculate_tDCF_EER(
            cm_scores_file=metric_path / 'dev_score.txt',
            asv_score_file=database_path / config['asv_dev_score_path'],
            output_file=metric_path / f'dev_t-DCF_EER_{epoch:03d}epo.txt',
            printout=False
        )
        torch.save(ens_weight_hist, ens_weight_save_path / f'ensemble-weight-log_{epoch}epo.pt')
        tqdm.write(f'ens_Loss: {ens_loss:.4f} | dev_eer: {dev_eer:3f} | dev_tdcf: {dev_tdcf:.5f} | ens_weights: {np.round(ens_weight, 2)}')
        writer.add_scalars('loss/students', {s: l for s, l in zip(model_config.keys(), epoch_losses)}, epoch)
        writer.add_scalar('loss/mean', ens_loss, epoch)

        ce_l, kd_l, class_l, ec_l = np.mean(epoch_parts, axis=0)
        writer.add_scalars('loss/components', dict(ce=ce_l, kd=kd_l, classroom=class_l, ec=ec_l), epoch)
        tqdm.write(f'loss parts | ce: {ce_l:.4f} | kd: {kd_l:.4f} | classroom: {class_l:.4f} | ec: {ec_l:.4f}')
        writer.add_scalar('dev_eer', dev_eer, epoch)
        writer.add_scalar('dev_tdcf', dev_tdcf, epoch)

        # Callback to exit early
        if dev_eer <= best_dev_eer:
            no_improve = 0
        elif not in_ramp:
            no_improve += 1

        best_dev_tdcf = min(dev_tdcf, best_dev_tdcf)
        if best_dev_eer >= dev_eer:
            tqdm.write(f'Best model found at epoch {epoch}')
            best_dev_eer = dev_eer
            best_epoch = epoch
            for i, s in enumerate(students):
                torch.save(s.state_dict(),
                           model_save_path / f'student{i+1}_epoch_{epoch}_{dev_eer:03.3f}.pth')
            best_ens_weight = ens_weight
            torch.save(best_ens_weight, ens_weight_save_path / 'best_ens_weight.pt')

            # Re-evaluate the epoch with new best results
            if str_to_bool(config['eval_all_best']):
                produce_evaluation_file(eval_dl, students, device,
                                        ens_weight, eval_score_path, eval_trial_path)
                eval_eer, eval_tdcf = calculate_tDCF_EER(
                    cm_scores_file=eval_score_path,
                    asv_score_file=database_path / config['asv_eval_score_path'],
                    output_file=metric_path / f't-DCF_EER_{epoch:03d}epo.txt'
                )

                log_text = f'epoch{epoch:03d}: '
                if eval_eer < best_eval_eer:
                    log_text += f'best eer, {eval_eer:.4f}%, '
                    best_eval_eer = eval_eer
                if eval_tdcf < best_eval_tdcf:
                    log_text += f'best tdcf, {eval_tdcf:.4f}'
                    best_eval_tdcf = eval_tdcf
                    for i, s in enumerate(students):
                        torch.save(s.state_dict(),
                                   model_save_path / f'student{i+1}_best.pth')
                if len(log_text) > 0:
                    tqdm.write(log_text)
                    f_log.write(log_text + '\n')
                    f_log.flush()

        writer.add_scalar('best_dev_eer', best_dev_eer, epoch)
        writer.add_scalar('best_dev_tdcf', best_dev_tdcf, epoch)

        lr = getattr(optimizers[0], 'base_optimizer', optimizers[0]).param_groups[0]['lr']
        dev_log_path = model_tag / 'dev_log.csv'
        header = 'epoch,stage,teacher_index,lr,loss,dev_eer,dev_tdcf,ce,kd,classroom,ec\n'
        if dev_log_path.exists():
            lines = dev_log_path.read_text().splitlines(keepends=True)
            if lines and lines[0] != header:
                dev_log_path.write_text(header + ''.join(lines[1:]))
        else:
            dev_log_path.write_text(header)
        with open(dev_log_path, 'a') as f:
            f.write(f'{epoch},{stage + 1},{current_index},{lr:.6e},{ens_loss:.6f},{dev_eer:.6f},{dev_tdcf:.6f},'
                    f'{ce_l:.6f},{kd_l:.6f},{class_l:.6f},{ec_l:.6f}\n')

        stopped_early = max_patience is not None and no_improve >= max_patience
        save_resume_state(
            model_tag, payload,
            build_train_state(
                epoch, current_index, students, optimizers, schedulers, cache, labels_all,
                ens_weight, ens_weight_hist, best_ens_weight,
                dict(epoch=best_epoch, dev_eer=float(best_dev_eer), dev_tdcf=float(best_dev_tdcf), eval_eer=float(best_eval_eer), eval_tdcf=float(best_eval_tdcf)),
                train_dl,
                no_improve=no_improve, stopped_early=stopped_early,
                stage_state=dict(stage=stage, stage_start=stage_start, ramp_from=ramp_from, eff_hp=eff_hp)
            )
        )

        if stopped_early:
            tqdm.write(f'Dev EER has not improved for {max_patience} epochs. Stopping early at epoch {epoch}.')
            break

    if best_epoch is None:
        best_epoch = max(int(p.name.split('_')[2]) for p in model_save_path.glob(f'student1_epoch_*_{best_dev_eer:03.3f}.pth'))
    for i, s in enumerate(students):
        s.load_state_dict(
            torch.load(model_save_path / f'student{i+1}_epoch_{best_epoch}_{best_dev_eer:03.3f}.pth', map_location=device)
        )

    # Final evaluation of best epoch with best checkpoints loaded
    print(f'Loaded students from best epoch {best_epoch} (dev_eer: {best_dev_eer:.3f})')
    print('Start final evaluation')
    produce_evaluation_file(eval_dl, students, device,
                            best_ens_weight, eval_score_path, eval_trial_path)
    eval_eer, eval_tdcf = calculate_tDCF_EER(
        cm_scores_file=eval_score_path,
        asv_score_file=database_path / config['asv_eval_score_path'],
        output_file=model_tag / 't-DCF_EER.txt'
    )
    f_log.write('=' * 5 + '\n')
    f_log.write(f'EER: {eval_eer:.3f}, min t-DCF: {eval_tdcf:.5f}')
    f_log.close()

    print(f'Training FINISHED. EER: {eval_eer:.3f}, min t-DCF: {eval_tdcf:.5f}')

def train_epoch(
        train_dl: DataLoader,
        model: nn.Module,
        s: int,
        teacher: nn.Module,
        cache: ClassroomCache,
        criterion: nn.Module,
        optim: torch.optim.Optimizer,
        device: torch.device,
        scheduler: torch.optim.lr_scheduler,
        hp: dict,
        ens_weight,
        labels_all: torch.Tensor,
        sched_name: str | None,
        t_cache: TeacherTrainCache,
        e_seed: int,
        record: bool=False,
):
    running_loss = 0
    running_parts = 0
    num_total = 0.0
    ii = 0
    model.train()
    teacher.eval()

    reseed_loader(train_dl, e_seed)
    n_prev = t_cache.n_cached
    caching = record and n_prev < len(train_dl)
    warned = False
    pbar = tqdm(train_dl, desc=f'Student {s+1}' + (' (caching teacher)' if caching else ''), leave=False, position=2)
    for k, (batch_x, batch_y, idx) in enumerate(pbar):
        batch_size = batch_x.size(0)
        num_total += batch_size
        ii += 1
        x_sum = batch_x.double().sum().item()
        batch_x = batch_x.to(device)
        batch_y = batch_y.view(-1).type(torch.int64).to(device)

        teacher_logits = t_cache.lookup(k, idx, x_sum)
        if teacher_logits is None:
            if not warned and (not record or k < n_prev):
                tqdm.write(f'Teacher cache mismatch at batch {k} (student {s+1}): ' +
                           ('re-recording stale entries.' if record else 'running teacher live.'))
                warned = True
            with torch.no_grad():
                _, teacher_logits = teacher(batch_x)
            if record:
                t_cache.store(k, idx, x_sum, teacher_logits)
        else:
            teacher_logits = teacher_logits.to(device, non_blocking=True)

        # First forward-backward pass
        optim.zero_grad()
        logits = model(batch_x)
        classroom = cache.get(s, idx, device, ens_weight)
        batch_loss = criterion(logits, batch_y, teacher_logits, classroom, **hp)
        running_loss += batch_loss.item() * batch_size
        running_parts = running_parts + criterion.last_parts * batch_size
        pbar.set_postfix(loss=f'{running_loss / num_total:.4f}')
        batch_loss.backward()
        optim.first_step()

        # Second forward-backward pass
        optim.zero_grad()
        criterion(model(batch_x), batch_y, teacher_logits, classroom, **hp).backward()
        optim.second_step()

        cache.update(s, idx, logits)
        labels_all[idx.cpu()] = batch_y.cpu()

        if scheduler is None:
            pass
        elif sched_name in ['cosine', 'keras_decay']:
            scheduler.step()
        else:
            raise ValueError(f'Scheduler error, got:{scheduler}')

    running_loss /= num_total
    cache.mark_filled(s)

    if record:
        t_cache.finish(ii)

    return running_loss, (running_parts / num_total).cpu().numpy()

def produce_evaluation_file(
        dl: DataLoader,
        models: list[nn.Module],
        device: torch.device,
        ens_weight: list,
        save_path: str | list,
        trial_path: str
) -> None:
    for m in models:
        m.eval()

    with open(trial_path, 'r') as f_trl:
        trial_lines = f_trl.readlines()

    fname_list = []
    score_list = []
    for batch_x, utt_id in dl:
        batch_x = batch_x.to(device)
        with torch.no_grad():
            batch_scores = None
            for m in models:
                batch_out = m(batch_x).unsqueeze(dim=1) # (B, 1, 2)

                if batch_scores is None:
                    batch_scores = batch_out
                else:
                    batch_scores = torch.cat([batch_scores, batch_out], dim=1) # (B, M, 2)

            ens_out = torch.einsum('ijk,j->ik', batch_scores, torch.as_tensor(ens_weight, dtype=batch_scores.dtype, device=batch_scores.device)).cpu() # (B, 2)
        fname_list.extend(utt_id)
        score_list.extend(ens_out[:, 1].tolist())

    assert len(trial_lines) == len(fname_list) == len(score_list)
    with open(save_path, 'w') as fh:
        for fn, sco, trl in zip(fname_list, score_list, trial_lines):
            _, utt_id, _, src, key = trl.strip().split(' ')
            assert fn == utt_id
            fh.write(f'{utt_id} {src} {key} {sco}\n')
    tqdm.write(f'Scores saved to {save_path}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Adversarial on Distillation Frameworks')
    parser.add_argument('--config',
                        dest='config',
                        type=str,
                        help='configuration file',
                        required=True
    )
    parser.add_argument('--teacher_config',
                        dest='teacher_config',
                        type=str,
                        help='teacher (AASIST) configuration file',
                        default='./config/AASIST.conf'
    )
    parser.add_argument('--teacher_anchor_cache',
                        dest='teacher_anchor_cache',
                        type=str,
                        help='anchor cache of teacher on a subset of developing dataloader',
                        default=None
    )
    parser.add_argument('--output_dir',
                        dest='output_dir',
                        type=str,
                        help='output directory for results',
                        default='./results'
    )
    parser.add_argument('--seed',
                        type=int,
                        default=21,
                        help='random seed (default: 21)'
    )
    parser.add_argument('--eval',
                        action='store_true',
                        help='when this flag is given, evaluates given model and exit'
    )
    parser.add_argument('--comment',
                        type=str,
                        default=None,
                        help='comment to describe the saved model'
    )
    parser.add_argument('--ens_weight_path',
                        type=str,
                        default=None,
                        help='directory to the model weight file (can be also given in the config file)'
    )
    parser.add_argument('--resume',
                        action='store_true',
                        help='when this flag is given, resumes training from the last epoch'
    )
    parser.add_argument('--fixed_teacher',
                        action='store_true',
                        help='use the final teacher checkpoint for all epochs (GS disabled)'
    )
    main(parser.parse_args())