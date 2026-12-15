00:54 [auto] started lane slm_j36: bash run_task.sh slm_j36 instances/J1J2__square_36_P_0.35.json states.py:sq_l4f8 --iters 300 --samples 2048 --chains 1024 --lr 0.02 --chunk 4096
00:55 [auto] lane slm_j36 ended, exit 1
00:55 [auto] started lane slm_j36: bash run_task.sh slm_j36 instances/J1J2__square_36_P_0.35.json states.py:sq_l4f8 --iters 300 --samples 2048 --chains 1024 --lr 0.02 --chunk 1024
01:25 01:58 [auto] lane slm_j36 ended, exit 0
01:27 [auto] started lane slm_j36_verify_1: bash vscore.sh slm_j36 instances/J1J2__square_36_P_0.35.json states.py:sq_l4f8 1
01:36 [auto] lane slm_j36_verify_1 ended, exit 0
01:36 01:36 [auto] lane slm_j36_verify_1 ended, exit 0
01:36 [auto] started lane slm_j36_verify_2: bash vscore.sh slm_j36 instances/J1J2__square_36_P_0.35.json states.py:sq_l4f8 2
01:41 [auto] lane slm_j36 ended, exit 0
01:43 [auto] lane slm_j36_verify_2 ended, exit 0
01:43 01:43 [auto] lane slm_j36_verify_2 ended, exit 0
