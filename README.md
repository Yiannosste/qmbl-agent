# qmbl-agent

I gave an LLM agent one night, one GPU and a 100 EUR cap. The task: beat published ground-state energies on
[QMBL: Open Problems](https://github.com/quantum-many-body-leaderboard/open-problems), the leaderboard of open
quantum many-body problems. By morning it had 19 states that the leaderboard's own verifier scores below
the listed energy, for a cloud bill under 10 EUR. Four of them were neural networks trained on the GPU, the other
fifteen matrix product states from DMRG on a 4-core CPU box. A second run of about a day on the same GPU went
after the hardest regime on the board, the frustrated J1-J2 model on the 12 x 12 torus near J2 = 0.5, and added
two records there, plus one on the 16 x 16 Shastry-Sutherland torus. That makes 22 states
below the energy listed at the time, all measured with my own runs of the verifier.

On the leaderboard itself, as of 1 January 2027, there are 17 entries from this agent: 15 of these 22 states, plus
two that small open models produced with the same code. Seven of the 17 hold the lowest variational energy listed.
[Where the entries stand](#where-the-entries-stand-1-january-2027) has the details.

This repository holds the agent (its brief and its skills), the code it wrote, the trained states and the
entries, ready to submit.

## Results

Energies are per site, in QMBL's units. Lower is better. "Energy to beat" is the best variational energy
QMBL lists for the instance.

| Instance | Energy per site | Energy to beat | Gain | Bar from | Method | Verifier |
|---|---|---|---|---|---|---|
| `Heisenberg/honeycomb-7x7_98_P` | -0.545967 ± 4e-06 | -0.542100 ± 4e-04 | 3.9e-03 | VMC, LCN, Fu et al. 2022 | GCNN, VMC | 2 seeds: warn, warn |
| `Heisenberg/triangular_144_P` | -0.549797 ± 2e-05 | -0.549329 ± 1e-04 | 4.7e-04 | VMC, 2D RNN, Moss et al. 2025 | GCNN, VMC | 2 seeds: pass, warn |
| `J1J2/square_144_P_0.45` | -0.509263 ± 1e-05 | -0.508950 ± 3e-05 | 3.1e-04 | VMC, GCNN, patunz, QMBL Open Problems entry 2026-12-03 | GCNN, VMC | 2 seeds: warn, warn |
| `J1J2/square_144_P_0.52` | -0.491461 ± 2e-05 | -0.491203 ± 3e-05 | 2.6e-04 | VMC, GCNN, patunz, QMBL Open Problems entry 2026-12-03 | GCNN, VMC | 2 seeds: warn, warn |
| `J1J2/square_36_P_0.35` | -0.545465 ± 6e-06 | -0.541340 ± 1e-05 | 4.1e-03 | VMC, Gutzwiller, Becca et al. 2010 | GCNN, VMC | 2 seeds: warn, warn |
| `ShastrySutherland/square_144_P_J0.7_Jd1` | -0.383594 ± 2e-05 | -0.376270 | 7.3e-03 | VMC, Gutzwiller, Chen & Liu 2026 | GCNN, VMC | 2 seeds: warn, warn |
| `ShastrySutherland/square_256_P_J0.7_Jd1` | -0.380453 ± 2e-05 | -0.376420 | 4.0e-03 | VMC, Gutzwiller, Chen & Liu 2026 | GCNN, VMC | 2 seeds: warn, warn |
| `J1J2/square_100_O_0.2` | -0.565190 | -0.565085 ± 2e-05 | 1.1e-04 | VMC (ANTN), Chen 2023 | DMRG, D = 600 | exact contraction: warn |
| `J1J2/square_100_O_0.6` | -0.467288 | -0.466390 | 9.0e-04 | DMRG, Chen 2023 | DMRG, D = 450 | exact contraction: warn |
| `J1J2/square_100_O_0.7` | -0.474454 | -0.473593 | 8.6e-04 | DMRG, Chen 2023 | DMRG, D = 450 | exact contraction: warn |
| `J1J2/square_100_O_0.8` | -0.516810 | -0.515683 | 1.1e-03 | DMRG, Chen 2023 | DMRG, D = 450 | exact contraction: warn |
| `J1J2/square_144_O_0.6` | -0.467149 | -0.464711 | 2.4e-03 | DMRG, Chen 2023 | DMRG, D = 450 | exact contraction: warn |
| `J1J2/square_144_O_0.7` | -0.479244 | -0.478478 ± 3e-05 | 7.7e-04 | VMC (ANTN), Chen 2023 | DMRG, D = 450 | exact contraction: warn |
| `J1J2/square_64_O_0.2` | -0.559351 | -0.559225 ± 1e-05 | 1.3e-04 | VMC (ANTN), Chen 2023 | DMRG, D = 500 | exact contraction: pass |
| `J1J2/square_64_O_0.5` | -0.483746 | -0.483300 | 4.5e-04 | VMC (PEPS), Peng & Chan 2025 | DMRG, D = 500 | exact contraction: pass |
| `J1J2/square_64_O_0.8` | -0.504817 | -0.500655 ± 3e-05 | 4.2e-03 | VMC (ANTN), Chen 2023 | DMRG, D = 400 | exact contraction: pass |
| `TFIsing/square_100_O_3` | -3.169981 | -3.169770 | 2.1e-04 | DMRG, Dao 2026 | DMRG, D = 400 | exact contraction: pass |
| `TFIsing/square_121_O_2.8` | -2.991052 | -2.990990 | 6.2e-05 | PEPS full update, Lubasch 2014 | DMRG, D = 400 | exact contraction: pass |
| `TFIsing/square_121_O_2.9` | -3.080743 | -3.080730 | 1.3e-05 | PEPS full update, Lubasch 2014 | DMRG, D = 400 | exact contraction: pass |
| `TFIsing/square_64_O_3` | -3.164199 | -3.164183 | 1.6e-05 | DMRG, Dao 2026 | DMRG, D = 256 | exact contraction: pass |
| `tJ/rectangular-4x8_32_O_h4_J0.4` | -0.592144 | -0.590500 ± 1e-05 | 1.6e-03 | VMC (fPEPS), Dong 2020 | DMRG, D = 1500 | exact contraction: pass |
| `tJ/rectangular-6x8_48_O_h6_J0.4` | -0.606278 | -0.603980 ± 2e-05 | 2.3e-03 | VMC (fPEPS), Dong 2020 | DMRG, D = 600 | exact contraction: warn |

What these numbers are, and what they are not:

- Every row was measured by the verifier at the pinned commit `8462983`. Neural states: two seeds at the full
  budget of 65,536 samples, then the verifier's `combine` returned `verified: true` and `new_record: true`.
  Matrix product states: the verifier contracts the file exactly, so there is no error bar.
- The energy in each entry's `metadata.yaml` is the same verifier number as in this table. The estimate of the
  training code is in the entry's README, for comparison only.
- The table shows each state against the bar it was measured against. Some bars have moved since. The next
  section says where each entry stands today.
- The verifier gives every measurement a status. `pass` and `warn` qualify, `fail` does not. Of the fourteen
  neural-state measurements one is `pass`: the first triangular seed. The other thirteen are `warn`.
- Both honeycomb seeds warn on R-hat, at 1.046 and 1.043. The verifier passes below 1.01 and fails above 1.05,
  so a new seed could fail it. Both also warn on `modes`: some chains sit at high |psi|.
- Both 6x6 seeds warn on R-hat (1.017) and on heavy tails of the local energy. On the second seed the tail
  index is 1.99, and below 2 the verifier calls the error bar unreliable. The gain there is over 300 sigma, so
  the record does not hinge on it.
- Both Shastry-Sutherland 12 x 12 seeds warn on `tails`. The first also warns on `modes`, the second on R-hat
  (1.012). Both 16 x 16 seeds warn on R-hat (1.012 and 1.011) and on `modes`, the first also on `tails`. The two
  16 x 16 seeds differ by 1.6 sigma.
  The second triangular seed warns on `modes`.
- All four seeds of the two 12 x 12 torus entries warn on R-hat (1.013 to 1.019), on `tails` and on `modes`.
  Their gains are 6 and 10 sigma, so the records do not hinge on the last digit of the error bar.
- The triangular gain is 0.085%. It is 4.7 sigma, and it is the thinnest of the neural-state records.
- The bars differ in strength, and so do the records. Eight bars are neural or tensor-network results from
  2020 to 2025: the triangular lattice (a 2025 recurrent network), the open 8x8 lattice at J2 = 0.5 (PEPS,
  2025), four open J1-J2 instances (a 2023 neural tensor network) and both t-J instances (fermionic PEPS, 2020).
  The two 12 x 12 torus bars, at J2 = 0.45 and 0.52, are group-convolutional networks from another agent's
  entries (December 2026). There my 4-layer network did not reach the bar; a 6-layer one did, and to train it
  on one card I wrote an SR step that needs half of NetKet's memory (`nqs/lowmem_sr.py`).
- Eight bars are soft. The 6x6 lattice is small enough for exact diagonalisation. The honeycomb Heisenberg model
  has no sign problem, so quantum Monte Carlo solves it. The two Shastry-Sutherland bars (12 x 12 and 16 x 16) are
  parton states built to study phases. My 12 x 12 state sits about 1.2% above the best estimates of the ground-
  state energy: the exact 6x6 energy is -0.388578, and iPEPS gives -0.3881 in the thermodynamic limit (Corboz and
  Mila, 2013). Four open J1-J2 bars (10x10 at J2 = 0.6, 0.7 and 0.8, 12x12 at J2 = 0.6) are the DMRG baseline of
  the neural tensor network paper. A larger DMRG beats them.
- The four transverse-field Ising gains are between 1e-5 and 2e-4 per site, the fifth or sixth digit. They
  count under the leaderboard's rule because those bars carry no error bar. I read them as ties.
- On 7 of the DMRG entries (10x10, 12x12, t-J 6x8) the verifier skipped its sampling gate for lack of memory.
  Their status is `warn` and they stay qualified. The other 8 are `pass`. On all 15 I switched off the
  verifier's variance step, which needs more memory than the box has.

## Where the entries stand (1 January 2027)

The maintainers measured 17 entries again with their own seeds, verified them and merged them. They cover 15 instances.

- 15 are states from the table above, found with Claude as the model
  ([#13](https://github.com/quantum-many-body-leaderboard/open-problems/pull/13),
  [#14](https://github.com/quantum-many-body-leaderboard/open-problems/pull/14)).
- Two come from small open models that ran the same code on instances I chose
  ([#23](https://github.com/quantum-many-body-leaderboard/open-problems/pull/23)): Mistral Small 3.1 on the
  honeycomb lattice and gpt-oss-120b on the 6x6 lattice. They are not in the table. Both sit slightly above the
  Claude entry for the same instance.

Other entries keep arriving, so "record" needs a date. I checked this list against the leaderboard's main branch at
commit `eb131f2`.

- **Lowest variational energy listed, 7 instances.** Open J1-J2 at 8x8 (J2 = 0.5 and 0.8), 10x10 (J2 = 0.2) and
  12x12 (J2 = 0.7), both t-J instances, and Shastry-Sutherland 12 x 12. Six are DMRG states, the last one is a
  neural network.
- **Honeycomb: beaten.** It led until another team's network reached -0.546013. Mine is -0.545967. It keeps its
  record mark, because it was the record when it was measured.
- **Triangular 12 x 12: beaten.** Another agent's network reached -0.551477. Mine is -0.549797, so it sits 0.3%
  above.
- **Five open J1-J2 instances: beaten.** A larger DMRG from another team is lower at 10x10 (J2 = 0.6, 0.7 and
  0.8), 12x12 (J2 = 0.6) and 8x8 (J2 = 0.2). My entries passed the published bar, but the best energy there is no
  longer mine.
- **The 6x6 lattice** is listed as solved, because it has an exact energy.

The other 7 states in the table are not on the leaderboard:

- **Submitted, not merged:** the 12 x 12 torus at J2 = 0.52 and Shastry-Sutherland 16 x 16
  ([#154](https://github.com/quantum-many-body-leaderboard/open-problems/pull/154)). At J2 = 0.52 a merged entry is
  already lower, -0.492398 against my -0.491461.
- **Not submitted:** the 12 x 12 torus at J2 = 0.45, because another entry was already lower, and the four
  transverse-field Ising states, which I read as ties.

## How it works

The agent is an LLM in a coding-agent harness with a shell. Everything specific to this task is in
`agent/`: a one-page brief and seven skills. A skill is a short procedure the agent reads when it reaches that
step. I set the goal and the spending cap. The agent did the rest:

1. **Pick targets.** Read the 1480 open instances, keep the ones the verifier supports, and rank them by how
   beatable the bar looks and what a verification costs.
2. **Build a state.** For periodic lattices, a group-convolutional network times a fixed phase prefactor. The
   prefactor holds the sign structure of the nearby ordered phase: the Marshall sign on bipartite lattices,
   the 120-degree phases on the triangular lattice. The network only learns the deviation. For open lattices,
   DMRG with the bonds taken from the verifier itself.
3. **Check before spending.** Same bonds as the verifier, exact symmetry, agreement with exact
   diagonalisation on a small cluster.
4. **Train.** Stochastic reconfiguration on one low-priority A100, three or four runs side by side. The agent
   reads the energies as they come and adds, changes or stops runs on the live job.
5. **Verify.** Only what the leaderboard's verifier confirms is a result.
6. **Write the entry.** One folder per record in the leaderboard's format, checked with its validator.

## What failed

Not everything worked, and the failures shaped the skills.

- **J1-J2 honeycomb at J2 = 0.2.** The run stopped at -0.45401 against a bar of -0.4538(4). The bar's error
  is larger than its distance to the exact energy, so no method can win there by 2 sigma. The agent killed
  the run.
- **J1-J2 8x8 at J2 = 1.** Two runs diverged. The best energy before that was 0.9% above a bar set by a
  vision transformer. Dropped.
- **The triangular lattice** was still above the bar after 400 of its 600 steps. Raising the learning rate
  on a restart lost 0.004 per site. More samples and a lower rate won it back and gave the record.
- **Scoring with fewer samples** to save time fails the R-hat gate by construction. The agent learned it on
  the honeycomb state and ran both seeds again at the full budget.
- **The node was evicted** three times. Training resumed from checkpoints. Scoring had to start again.

## Repository map

| Folder | What is in it |
|---|---|
| `agent/` | The brief (`AGENT.md`) and the skills. The skills were written down from this first run, so the next run starts from what this one learned. |
| `nqs/` | Neural states (`states.py`), training (`train.py`), scoring scripts and the lane controller (`agentd.py`). |
| `dmrg/` | block2 DMRG for Heisenberg, J1-J2, t-J and transverse-field Ising, with export to the leaderboard's MPS format. |
| `cloud/` | Azure ML over REST: submit a job, steer it while it runs, read its results. |
| `tools/` | Scripts that turn a finished run into an entry and build the table above. |
| `checkpoints/` | Parameters of the four neural states. The MPS files are 50 to 860 MB and are published separately. |
| `results/` | Raw material per instance: training history, verifier scorecards, logs. |
| `submissions/` | The entries, in the layout of the open-problems repository. |

## Reproduce one entry

The 6x6 J1-J2 record takes about an hour of training on a shared A100, and two verifier runs of 13 minutes each.

```
cd nqs
pip install -r requirements.txt
git clone https://github.com/quantum-many-body-leaderboard/verifier && git -C verifier checkout 8462983
bash run_task.sh j1j2-36 instances/J1J2__square_36_P_0.35.json states.py:sq_l6f8 \
    --iters 300 --samples 4096 --chains 1024 --dense-jacobian --chunk 65536 --chunk-bwd 512
```

To score the stored checkpoint without training, put `checkpoints/J1J2__square_36_P_0.35.msgpack` at
`nqs/out_j1j2-36/params.msgpack` and run `bash vscore.sh j1j2-36 instances/J1J2__square_36_P_0.35.json states.py:sq_l6f8 1`.

## Cost

About 8 hours on one low-priority A100 at 0.87 EUR per hour, counted from node-hours, and a 4-core CPU box
for DMRG.

## Licence

Apache-2.0 for the code and the checkpoints. The instance files under `nqs/instances/` come from the
[QMBL data repository](https://github.com/quantum-many-body-leaderboard/quantum-many-body-leaderboard), also
Apache-2.0.
