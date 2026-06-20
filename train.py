import os
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from model import Model
from dataset import DatasetImage


#  HÀM TRAIN CHÍNH 
def train_model(train_json, val_json, pre_checkpoint=None, gpu='0', task='task1',
                epochs=400, batch_size=1, lr=1e-4, workers=4):

    print(f"Bắt đầu huấn luyện mô hình (Gộp chung phương tiện). Phiên bản: {task}")

    os.makedirs('../checkpoint', exist_ok=True)
    os.makedirs('../history', exist_ok=True)
    os.makedirs('../model', exist_ok=True)

    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    weight_decay = 5e-4
    print_freq   = 30

    # Model 
    model = Model().cuda()

    # Loss
    criterion = nn.SmoothL1Loss(reduction='sum').cuda()

    # Optimizer
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                                 lr=lr, weight_decay=weight_decay)

    # Scheduler & Early Stopping
    early_stopping = EarlyStopping(patience=30, min_delta=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-8
    )

    # History
    history_file = f'../history/training_history_{task}.json'
    history = {
        'train_loss': [], 'val_mae': [], 
        'learning_rate': [], 'epochs': [],
        'train_loss_min': [], 'train_loss_max': []
    }

    start_epoch = 0
    best_prec1 = 1e6

    # Load Checkpoint
    if pre_checkpoint and os.path.isfile(pre_checkpoint):
        print(f"Train tiếp tục từ checkpoint: '{pre_checkpoint}'")
        checkpoint = torch.load(pre_checkpoint)

        start_epoch = checkpoint['epoch']
        best_prec1 = checkpoint.get('best_prec1', 1e6)

        model.load_state_dict(checkpoint['state_dict'])
        
        if 'optimizer' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
        if 'scheduler' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler'])
        if 'best_prec1' in checkpoint:
            early_stopping.best_score = checkpoint['best_prec1']

        print(f"Load thành công. Tiếp tục từ Epoch {start_epoch}")

        if os.path.exists(history_file):
            with open(history_file, 'r') as f:
                history = json.load(f)
            for key in ['train_loss', 'val_mae', 'learning_rate', 'epochs']:
                history[key] = history[key][:start_epoch]
    
    # Load dữ liệu 
    with open(train_json, 'r') as f:
        train_list = json.load(f)
    with open(val_json, 'r') as f:
        val_list = json.load(f)

    # Vòng lặp train
    for epoch in range(start_epoch, epochs):

        print(f"\n{'═'*65}")
        print(f"Epoch {epoch:3d}")
        print(f"{'═'*65}")

        losses, current_lr = train_epoch(train_list, model, criterion, optimizer,
                                        epoch, batch_size, workers, print_freq)

        val_mae = validate_epoch(val_list, model, batch_size)

        scheduler.step(val_mae)
        current_lr = optimizer.param_groups[0]['lr']

        # Ghi history
        history['epochs'].append(epoch)
        history['train_loss'].append(float(losses.avg))
        history['val_mae'].append(float(val_mae))
        history['learning_rate'].append(float(current_lr))
        history['train_loss_min'].append(float(losses.min))
        history['train_loss_max'].append(float(losses.max))

        with open(history_file, 'w') as f:
            json.dump(history, f, indent=4)

        # Checkpoint
        is_best = val_mae < best_prec1
        best_prec1 = min(val_mae, best_prec1)

        print(f"\nMAE: {val_mae:.3f} | Best: {best_prec1:.3f} | LR: {current_lr:.2e}")

        save_state = {
            'epoch': epoch + 1,
            'task': task,
            'state_dict': model.state_dict(),
            'best_prec1': best_prec1,
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
        }
        torch.save(save_state, f'../checkpoint/checkpoint_{task}.pth')

        if is_best:
            torch.save(save_state, f'../model/model_best_{task}.pth')
            print("Lưu best model.")

        if early_stopping(val_mae):
            print(f'Early stopping ở Epoch {epoch}.')
            break

    print("\nKẾT THÚC HUẤN LUYỆN.")



#  TRAIN MỘT EPOCH
def train_epoch(train_list, model, criterion, optimizer,
                epoch, batch_size, workers, print_freq):

    losses = AverageMeter()
    losses_l1 = AverageMeter()
    losses_ssim = AverageMeter()
    batch_time = AverageMeter()
    data_time = AverageMeter()

    train_loader = torch.utils.data.DataLoader(
        DatasetImage(
            train_list,
            shuffle=True,
            transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ]),
            train=True,
            batch_size=batch_size,
            num_workers=workers
        ),
        batch_size=batch_size,
        drop_last=True
    )

    current_lr = optimizer.param_groups[0]['lr']
    print(f'[EPOCH {epoch}] LR: {current_lr:.2e}')

    model.train()
    end = time.time()

    for i, (img, target) in enumerate(train_loader):
        data_time.update(time.time() - end)

        img    = img.cuda()
        target = target.type(torch.FloatTensor).cuda()
        output = model(img)

        # Tính Loss duy nhất cho tất cả phương tiện
        loss = criterion(output, target) / batch_size

        losses.update(loss.item())

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()

        if i % print_freq == 0 or i == len(train_loader) - 1:
            print(f'  [{i:4d}/{len(train_loader)}] '
                  f'Load: {data_time.val:.3f}s | '
                  f'Loss: {losses.val:.5f}')

    print(f'\n  Epoch {epoch} xong → Loss avg: {losses.avg:.5f}')
    return losses, current_lr


#  VALIDATION
def validate_epoch(val_list, model, batch_size):
    print('\nBắt đầu Validation...')
    test_loader = torch.utils.data.DataLoader(
        DatasetImage(
            val_list,
            shuffle=False,
            transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ]),
            train=False
        ),
        batch_size=batch_size
    )

    model.eval()
    mae = 0.0

    with torch.no_grad():
        for img, target in test_loader:
            img    = img.cuda()
            target = target.type(torch.FloatTensor).cuda()
            output = model(img)

            # Tính MAE tổng
            pred_count   = output.sum().item()
            target_count = target.sum().item()
            mae += abs(pred_count - target_count)

    mae /= len(val_list)
    print(f'  Validation MAE: {mae:.3f}')

    return mae


#  UTILITIES
class EarlyStopping:
    def __init__(self, patience=40, min_delta=0.01):
        self.patience   = patience
        self.min_delta  = min_delta
        self.counter    = 0
        self.best_score = None

    def reset(self):
        self.counter    = 0
        self.best_score = None

    def __call__(self, val_mae):
        score = float(val_mae)
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score - self.min_delta:
            self.best_score = score
            self.counter    = 0
        else:
            self.counter += 1
            print(f'  [EarlyStopping] Không cải thiện: {self.counter}/{self.patience}')
            if self.counter >= self.patience:
                return True
        return False

class AverageMeter:
    def __init__(self):
        self.reset()
    def reset(self):
        self.val = 0; self.avg = 0; self.sum = 0; self.count = 0
        self.min = float('inf'); self.max = float('-inf')
    def update(self, val, n=1):
        self.val = val; self.sum += val * n; self.count += n
        self.avg = self.sum / self.count
        if val < self.min: self.min = val
        if val > self.max: self.max = val