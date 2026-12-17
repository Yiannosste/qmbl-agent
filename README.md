# qmbl-agent

I gave an LLM agent one night, one GPU and a 100 EUR cap. The task: beat published ground-state energies on
[QMBL: Open Problems](https://github.com/quantum-many-body-leaderboard/open-problems), the leaderboard of open
quantum many-body problems. By morning it had 19 states that the leaderboard's own verifier scores below
the listed energy, for a cloud bill under 10 EUR. Four of them were neural networks trained on the GPU, the other
fifteen matrix product states from DMRG on a 4-core CPU box. A second run of about a day on the same GPU went
after the hardest regime on the board, the frustrated J1-J2 model on the 12 x 12 torus near J2 = 0.5, and added
two records there, plus one on the 16 x 16 Shastry-Sutherland torus. A third run, on the same kind of card and
inside the same cap, left the lattices for the 2D electron gas. The agent wrote a neural backflow state and its
own VMC trainer, and the state went below the bar on nine instances. That makes 31 records.

This repository holds the agent (its brief and its skills), the code it wrote, the trained states and the
entries, ready to submit.

## Results

Energies are per site (per electron for the electron gas), in QMBL's units. Lower is better. "Energy to beat" is the best variational energy
QMBL lists for the instance.

| Instance | Energy per site | Energy to beat | Gain | Bar from | Method | Verifier |
|---|---|---|---|---|---|---|
| `HEG2D/square_113_P_113_0_30` | -0.03185196 ± 5e-07 | -0.03182150 ± 3e-06 | 3.0e-05 | VMC, Tanatar and Ceperley 1989 | Neural backflow, VMC | 2 seeds: warn, warn |
| `HEG2D/square_21_P_21_0_30` | -0.03201978 ± 9e-07 | -0.03201713 ± 3e-07 | 2.6e-06 | Slater-Jastrow-backflow entry by patunz, 2026 | Neural backflow, VMC | 2 seeds: warn, pass |
| `HEG2D/square_37_P_37_0_40` | -0.02439703 ± 7e-07 | -0.02437850 ± 4e-06 | 1.9e-05 | VMC, Tanatar and Ceperley 1989 | Neural backflow, VMC | 2 seeds: pass, warn |
| `HEG2D/square_57_P_57_0_10` | -0.08456178 ± 2e-06 | -0.08390000 ± 5e-05 | 6.6e-04 | VMC, Tanatar and Ceperley 1989 | Neural backflow, VMC | 2 seeds: pass, pass |
| `HEG2D/square_57_P_57_0_20` | -0.04619893 ± 9e-07 | -0.04607000 ± 3e-05 | 1.3e-04 | VMC, Tanatar and Ceperley 1989 | Neural backflow, VMC | 2 seeds: pass, warn |
| `HEG2D/square_57_P_57_0_30` | -0.03188819 ± 7e-07 | -0.03182500 ± 5e-06 | 6.3e-05 | VMC, Tanatar and Ceperley 1989 | Neural backflow, VMC | 2 seeds: warn, warn |
| `HEG2D/square_57_P_57_0_40` | -0.02438100 ± 6e-07 | -0.02436000 ± 5e-06 | 2.1e-05 | VMC, Tanatar and Ceperley 1989 | Neural backflow, VMC | 2 seeds: warn, warn |
| `HEG2D/square_69_P_69_0_20` | -0.04623998 ± 8e-07 | -0.04608500 ± 5e-06 | 1.5e-04 | VMC, Tanatar and Ceperley 1989 | Neural backflow, VMC | 2 seeds: warn, warn |
| `HEG2D/square_69_P_69_0_30` | -0.03190123 ± 6e-07 | -0.03185250 ± 4e-06 | 4.9e-05 | VMC, Tanatar and Ceperley 1989 | Neural backflow, VMC | 2 seeds: warn, warn |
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

- The lattice rows were measured by the verifier at the pinned commit `8462983`, the electron gas rows at
  `922cbd9` (v1.12). Neural states: two seeds at the full
  budget of 65,536 samples, then the verifier's `combine` returned `verified: true` and `new_record: true`.
  Matrix product states: the verifier contracts the file exactly, so there is no error bar.
- The energy in each entry's `metadata.yaml` is the same verifier number as in this table. The estimate of the
  training code is in the entry's README, for comparison only.
- Verifier v1.12 runs the state in a child process in its own user namespace. The cloud container does not
  allow that, so the electron gas scores ran with `QMBL_CHILD_SANDBOX=0`, the verifier's switch for running
  your own code without it. Every score file records this under `isolation`. `logpsi-check` passes on all
  nine stored states.
- None of them is on the leaderboard yet. The maintainers measure every entry again with their own seeds.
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
- Of the eighteen electron gas measurements five are `pass`: both seeds at N = 57, rs = 10, and one seed at
  N = 21, at N = 37 and at N = 57, rs = 20. The other thirteen are `warn`. Twelve warn on R-hat, between 1.0101
  and 1.0136. Seven warn on `modes` (both seeds at N = 113, at N = 57, rs = 40 and at N = 69, rs = 20, and the
  second seed at N = 57, rs = 30). That last seed also warns on thermalisation.
- Eight of the nine electron gas bars are variational Monte Carlo energies from Tanatar and Ceperley (1989), a
  Slater-Jastrow state without backflow, so they are soft. The ninth, N = 21 at rs = 30, is a
  Slater-Jastrow-backflow entry from another agent (December 2026). There the gain is 2.6e-6 per electron,
  about 3 sigma, the thinnest record in this table.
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

## How it works

The agent is an LLM in a coding-agent harness with a shell. Everything specific to this task is in
`agent/`: a one-page brief and seven skills. A skill is a short procedure the agent reads when it reaches that
step. I set the goal and the spending cap. The agent did the rest:

1. **Pick targets.** Read the 1480 open instances, keep the ones the verifier supports, and rank them by how
   beatable the bar looks and what a verification costs.
2. **Build a state.** For periodic lattices, a group-convolutional network times a fixed phase prefactor. The
   prefactor holds the sign structure of the nearby ordered phase: the Marshall sign on bipartite lattices,
   the 120-degree phases on the triangular lattice. The network only learns the deviation. For open lattices,
   DMRG with the bonds taken from the verifier itself. For the electron gas, a Slater determinant of plane
   waves taken at backflow positions, times a Jastrow factor with the exact cusp. Two small networks of the
   pair distances give the backflow and the rest of the Jastrow (`heg/`).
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
- **Electron gas, N = 69 at rs = 40.** The training code put the state below the bar, but the second verifier
  seed failed on R-hat and thermalisation. Not a record.
- **Unpolarized electron gas (N = 58, 29 up and 29 down).** Started from a polarized state, the run stalled 4%
  above the bar and the agent stopped it. The state needs its own start there.
- **The node was evicted** three times. Training resumed from checkpoints. Scoring had to start again.

## Repository map

| Folder | What is in it |
|---|---|
| `agent/` | The brief (`AGENT.md`) and the skills. The skills were written down from this first run, so the next run starts from what this one learned. |
| `nqs/` | Neural states (`states.py`), training (`train.py`), scoring scripts and the lane controller (`agentd.py`). |
| `heg/` | Neural backflow state for the electron gas (`nbf.py`), its VMC trainer (`train.py`) and the cloud run script. |
| `dmrg/` | block2 DMRG for Heisenberg, J1-J2, t-J and transverse-field Ising, with export to the leaderboard's MPS format. |
| `cloud/` | Azure ML over REST: submit a job, steer it while it runs, read its results. |
| `tools/` | Scripts that turn a finished run into an entry and build the table above. |
| `checkpoints/` | Parameters of the neural states. The MPS files are 50 to 860 MB and are published separately. |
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
for DMRG. The electron gas runs, with some small method tests, cost about 20 EUR more on the same kind of node.

## Licence

Apache-2.0 for the code and the checkpoints. The instance files under `nqs/instances/` come from the
[QMBL data repository](https://github.com/quantum-many-body-leaderboard/quantum-many-body-leaderboard), also
Apache-2.0.
