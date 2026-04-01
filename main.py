#!/usr/bin/env python3
# coding: utf-8

""" 调用示例 """
import torch
from torch.utils.data import DataLoader
from dataloader.memmap_dataset import GPTMemmapDataset
from my_class.GPTModel import GPTModel
from constant import HYPER_PARAMETERS, GPT_CONFIG_355M as GPT_CONFIG, tokenizer
from my_functions import train_model_simple

model_dir = r"./data/muilt_bin_data_mini/"
train_dataset: GPTMemmapDataset = GPTMemmapDataset(
    path=f"{model_dir}/train.bin",
    context_length=GPT_CONFIG['context_length'],
    # context_length=256
)
val_dataset: GPTMemmapDataset = GPTMemmapDataset(
    path=f"{model_dir}/val.bin",
    context_length=GPT_CONFIG['context_length']
    # context_length=256
)
print("训练数据对象加载完成")
batch_size, num_workers = 8, 8
train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_workers,
    pin_memory=True
)

val_loader = DataLoader(
    dataset=val_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_workers,
    pin_memory=True
)

print(f"查看loader的size，train:{len(train_loader)},val:{len(val_loader)}")
print("train_loader,val_loader加载完成")
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"当前使用设备：{device}")

model = GPTModel(GPT_CONFIG)
model.to(device)
print("模型加载完成")
lr, weight_decay, num_epochs, eval_freq, eval_iter = \
    HYPER_PARAMETERS['lr'], \
    HYPER_PARAMETERS['weight_decay'], \
    HYPER_PARAMETERS['num_epochs'], \
    HYPER_PARAMETERS['eval_freq'], \
    HYPER_PARAMETERS['eval_iter']
optimizer = torch.optim.AdamW(
    model.parameters(), lr=lr, weight_decay=weight_decay)
print("开始训练数据")
train_losses, val_losses, tokens_seen = train_model_simple(
    model, train_loader, val_loader, optimizer, device,
    init_epoch=0, num_epochs=num_epochs, eval_iter=eval_iter,
    start_context="Every effort moves you", tokenizer=tokenizer
)

print(
    f"最终训练损失：{sum(train_losses)}，验证损失：{sum(val_losses)}，参数总数量：{sum(tokens_seen)}")
