@echo off
setlocal
cd /d %~dp0\..\..

D:\ProgramData\anaconda3\envs\fukan\python.exe E:\code\LTFAD-main-clear\main.py --dataset HAI --result_root E:\code\LTFAD-main-clear\result\search_multivar_v2\runs\20260612_123952\00001_HAI --checkpoint_name HAI_v2_00001.pt --threshold_sweep 0.100,0.200,0.300,0.400,0.500,0.600,0.700,0.750,0.800,0.850,0.875,0.900,0.925,0.940,0.950,0.960,0.970,0.975,0.980,0.985,0.990,0.992,0.994,0.995,0.996,0.997,0.998,0.999 --anormly_ratio 0.999 --seed 42 --lr 0.0002 --batch_size 128 --prototype_weight_mode learned_linear --prototype_weight_temperature 1.0 --win_size 10 --prototype_k 80 --prototype_top_k 3 --flatten_conv_channels 64 --num_epochs 5 --pretrain_encoder_epochs 3
