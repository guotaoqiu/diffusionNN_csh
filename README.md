# diffusionNN_csh

Scripts for two connected tasks:

1. **A diffusion model for atomic structures of C-S-H and C-A-S-H** (the Python package `cshdiff` and the
   scripts in `tools/`). An equivariant network learns to remove noise from the heavy atoms (Ca, Si, Al, O) of
   a structure in a fixed periodic cell. It can generate structures, restore distorted ones, and be guided by
   a pair distribution function G(r). Hydrogen is added afterwards by rule.
2. **MACE potentials for the molecular dynamics and the DFT labels around such a generator** (the scripts in
   `mace/`): molecular dynamics with a MACE foundation model, conversion of DFT frames into MACE training
   files, fine-tuning of a foundation model, and training from scratch.

This is research code. Section 2 lists for every step whether we have run it on a GPU cluster, whether it is
only covered by tests, or whether it is written from the documentation and not run yet. Please read that
table before you rely on a script.

## 1. Layout

```
cshdiff/        the package: observables, denoiser, noise process, layer rule, hydrogen placement, CIF reader
tools/          command-line scripts of the diffusion model (training, generation, analysis, LAMMPS helpers)
mace/           MACE scripts: MD driver, data conversion, error tables, fine-tuning, training, annealing
jobs/           Slurm templates
tests/          pytest tests
requirements.txt
```

| File | Purpose |
|---|---|
| `tools/train_denoiser.py` | train, continue, fine-tune the denoiser; generate and restore structures |
| `tools/analyze.py` | observables of structures (Q species, chain length, coordination, OH, water, density), one CSV row each |
| `tools/summarize.py` | binned summary of such a table |
| `tools/protonate.py` | add hydrogen to a heavy-atom structure by rule |
| `tools/lmp_relax.py` | staged relaxation with a DeePMD model in LAMMPS |
| `tools/md_gr.py` | G(r) averaged over an MD run in LAMMPS, compared with measured curves |
| `tools/eval_models.py`, `tools/lmp_eval.py` | energy and force errors of DeePMD models, in Python and through LAMMPS |
| `tools/make_structures.py` | run pyCSH or CASHgen over a grid of compositions |
| `tools/minerals.py` | mineral CIF files to labelled heavy-atom structures |
| `tools/set_spacing.py` | set the layer distance of a tobermorite-like structure |
| `tools/xcheck_pdf.py` | check of the G(r) operator against diffpy |
| `mace/mace_md.py` | MD with a MACE model: test, benchmark, run, analysis |
| `mace/anneal_md.sh` | heating and cooling schedule as a chain of MD runs |
| `mace/make_extxyz.py` | DFT frames (DeePMD npy or any ASE-readable output) to `train.xyz`, `valid.xyz`, `test.xyz` |
| `mace/compare_extxyz.py` | error table of a MACE model against the DFT labels |
| `mace/finetune_mace.sh` | fine-tune a foundation model (plain, or with replay) |
| `mace/train_mace.sh` | train a MACE model from scratch |

Every Python script prints its usage with `--help`, and the text at the top of each file explains the
method in more detail than this README.

## 2. Status of every step

| Step | Script | Status |
|---|---|---|
| Table of observables, packing of a training set | `analyze.py`, `train_denoiser.py --save-frames` | run on the public C-S-H set (11,340 frames) |
| Training of the denoiser, continued over several jobs | `train_denoiser.py`, `--resume` | run on one RTX 4090 (100,000 steps, about 2.4 h); covered by tests |
| Training with the main layers kept | `train_denoiser.py --keep-layer` | run on one RTX 4090; covered by tests |
| Fine-tuning of a trained denoiser on other structures | `train_denoiser.py --load MODEL --steps N` | covered by a test with a small network; no production run yet |
| Generation, restoring, guidance by G(r) | `train_denoiser.py --steps 0 ...`, `--restore` | run on CPU and GPU; covered by tests |
| Hydrogen by rule, layer distance, minerals | `protonate.py`, `set_spacing.py`, `minerals.py` | run; covered by tests |
| Relaxation and MD with a DeePMD model in LAMMPS | `lmp_relax.py`, `md_gr.py`, `lmp_eval.py`, `eval_models.py` | run on a CPU cluster with the published CSH-MLP model |
| MD with a MACE foundation model | `mace_md.py` | run on one RTX 4090 with MACE-MH-1 at 300 K (two runs of 20 ps, 1,664 atoms) |
| MACE in an ASE script of your own | example at the start of section 6 | the two calculator calls are those of `mace_md.py`; the rest was run with stand-in calculators only |
| Heating and cooling schedule | `anneal_md.sh` | tested with a Lennard-Jones stand-in only; not run with MACE |
| DFT frames to MACE files, error table | `make_extxyz.py`, `compare_extxyz.py` | covered by tests; the converter was also run on a part of the public C-S-H set |
| Fine-tuning of a MACE foundation model | `finetune_mace.sh` | **not run yet**; written from the documentation and source of mace-torch 0.3.17; only the command line is tested |
| Training of a MACE model from scratch | `train_mace.sh` | **not run yet**; same as above |
| Slurm templates | `jobs/*.slurm` | run as plain bash scripts on a laptop; adapt the `#SBATCH` lines to your cluster |

## 3. Installation

Two Python environments are needed, because `mace-torch` pins `e3nn==0.4.4` and the diffusion code was
developed with newer versions of e3nn. We did not try the diffusion code with e3nn 0.4.4.

**Environment A, diffusion model** (Python 3.11 or newer):

```bash
python -m venv env_nn
source env_nn/bin/activate
pip install -r requirements.txt
```

Versions that we used: torch 2.3.0 with e3nn 0.5.1 on a CPU, and torch 2.12.0 with e3nn 0.6.0 on CUDA;
numpy 1.26, scipy 1.15, ase 3.22. A training of full size needs a GPU. On a laptop CPU one step of the
full network takes several seconds, on an RTX 4090 about 0.09 s.

**Environment B, MACE** (Python 3.11 or newer, torch 2.5 or newer):

```bash
python -m venv env_mace
source env_mace/bin/activate
pip install mace-torch torch-dftd
pip install cuequivariance cuequivariance-torch cuequivariance-ops-torch-cu12   # optional, see section 6.1
```

`torch-dftd` gives the D3 dispersion. The cuEquivariance packages are optional and need an NVIDIA GPU. They
make MACE about twice as fast and use a third of the memory (table in section 6.1). Follow the MACE
documentation for the package names that fit your CUDA version.

**Optional programs.** `lmp_relax.py`, `md_gr.py` and `lmp_eval.py` write inputs for LAMMPS built with
DeePMD-kit (`pair_style deepmd`) and read its output. `eval_models.py` needs the `deepmd` Python package.
`xcheck_pdf.py` needs `diffpy.srreal`. `make_structures.py` needs the source of pyCSH or CASHgen.

**Tests.**

```bash
python -m pytest -q tests
```

The 78 tests take about three minutes on a CPU. Three of them are skipped when there is no GPU and no
`diffpy.srreal`. The MACE scripts are tested as far as they work without MACE: data conversion, error
table, the MD driver with a Lennard-Jones stand-in, and the command lines of the training scripts. The
tests run with one thread, because some of them compare two trainings number by number and a
multi-threaded sum can differ in the last digits from run to run.

## 4. Data

### 4.1 The public C-S-H data set

The diffusion model was trained on the public CSH-MLP data set (DFT energies and forces of C-S-H
structures built with pyCSH, Ca/Si from 0.83 to 2.50), which is distributed with the CSH-MLP potential at
<https://doi.org/10.6084/m9.figshare.33277095>. The data are in the DeePMD npy format: one folder per
system with `type.raw`, `type_map.raw` and `set.000/{box,coord,energy,force}.npy`. The copy we used holds
11,340 frames of 688 compositions: the DFT-optimised structures and their strained copies. It has no
virial, so it carries no stress labels.

### 4.2 Table of observables

```bash
python tools/analyze.py --deepmd "CSH dataset" --frame -1 --nproc 8 --out data/observables.csv
```

`"CSH dataset"` is the unpacked folder with its `training` and `validation` parts; every system below it
is read. `--frame -1` takes every frame and adds the energy and the largest force of each. The table has
one row per frame: composition, density, Q species, mean chain length, Si-OH, Ca-OH, water, coordination
numbers. A binned view:

```bash
python tools/summarize.py data/observables.csv --by ca_si --step 0.1 --fmax 0.05
```

### 4.3 The training set of the diffusion model

The model learns from relaxed structures only. The next call takes the frames with a largest force below
0.05 eV/A and writes them into one file:

```bash
python tools/train_denoiser.py --out runs/none --deepmd "CSH dataset" \
    --table data/observables.csv --fmax 0.05 --save-frames data/relaxed_frames.npz
```

For the public set this gives 1,886 structures. The call prints a checksum of the file, so that two
machines can be seen to train on the same set. Later calls read the file with `--frames`.

Your own structures can be given directly as POSCAR-type files with all atoms (`--poscar "new/*.vasp"`),
also together with `--deepmd` or `--frames`, and packed in the same way. What the model reads from a
structure: the heavy atoms Ca, Si, Al and O, for every O the number of H it carries (none, hydroxyl,
water), and as condition Ca/Si, Al/Si, H2O/Si and the density. Other elements are not supported
(section 9).

## 5. The diffusion model

### 5.1 Training

The base model (all heavy atoms get noise), as we ran it:

```bash
python tools/train_denoiser.py --frames data/relaxed_frames.npz --out runs/base \
    --seed 1 --hidden "48x0e + 24x1o + 12x2e" --blocks 4 --rcut 5.0 --lr 3e-3 --batch 8 \
    --steps 100000 --eval-every 1000 --keep-every 20000 --threads 4 --device cuda
```

The model with the main layers kept, which is the one we used afterwards:

```bash
python tools/train_denoiser.py --frames data/relaxed_frames.npz --out runs/kept \
    --keep-layer --keep-sigma 0.1 --layer-rule 2 1 4 \
    --seed 1 --hidden "48x0e + 24x1o + 12x2e" --blocks 4 --rcut 5.0 --lr 3e-3 --batch 8 \
    --steps 100000 --eval-every 1000 --keep-every 20000 --threads 4 --device cuda
```

With `--keep-layer` the atoms of the main layers (the Ca-O sheets with the paired silicate tetrahedra,
found from the heavy atoms by `cshdiff/parts.py`) never get more noise than `--keep-sigma` (A). The bridging
tetrahedra, the Ca between the layers and the O that belong to no paired tetrahedron get the full noise.
The model then generates the interlayer on given layers. `--layer-stats` prints what the rule finds in the
structures of a set and stops, which is worth a look before a training on new structures.

The three numbers of `--layer-rule` are the fewest layer Ca of a sheet O, the fewest sheet O of a paired
tetrahedron and the fewest sheet O of a layer Ca. `2 1 4` is the default and the rule of our model. The
stricter `2 2 4` finds the same layers in 14 A tobermorite, but relaxed C-S-H structures have paired
tetrahedra that are left with one sheet O: on the 1,886 structures of the public set `2 2 4` finds no main
layer in 29 and passes the two checks that `--layer-stats` prints (as many layer Ca as paired tetrahedra,
every paired tetrahedron with one paired partner) in 1,212, against all found and 1,841 passed for
`2 1 4`. Both rules are made for layers of the tobermorite type. In jennite `2 1 4` marks a part of the
structure that is no such layer (`2 2 4` marks nothing), and the two checks show it. A model file stores
the rule it was trained with, and everything done with that model uses the stored rule.

Numbers for orientation: the network above has about 240,000 parameters. With 1,697 training structures
(10 % of the compositions are held out whole), 100,000 steps took 2.4 h on one RTX 4090 and 8 GB of host
memory were enough.

What is written:

- `RUN/model.pt`: weights, averaged weights, optimiser, random numbers, settings.
- `RUN/model_0020000.pt` and so on: copies every `--keep-every` steps.
- `RUN/train_log.csv` and the same lines on the screen: the training loss and the loss on held-out
  structures at five noise levels (1 means nothing learned; the level that can be reached depends on
  sigma), and how many oxygen labels are right.
- With `--sample N`: `RUN/samples.csv` and `RUN/samples/*.vasp` (section 5.4).

### 5.2 Continuing a training over several jobs

`model.pt` holds everything that is needed to go on. `--steps` describes the whole training, `--minutes`
or `--job-steps` end one job:

```bash
python tools/train_denoiser.py [the same options as the first time] --steps 100000 --minutes 270 --resume
```

Called again and again with the same options, this takes the same steps as one long run (tests check
this number by number, for `--job-steps` and for `--minutes`). `--resume` on an empty folder starts a new
training, so one command line serves for the first and all later jobs (`jobs/train_nn.slurm`).

`--total-minutes` is a different thing: it gives the whole training a time. The learning rate then also
falls with the time used, where that is ahead of the steps, and the training ends when the time is used up,
whatever the step count; `--resume` then has nothing left to do. Use it for a training by time (a very
large `--steps` with `--total-minutes 600`, for example), not to end a job.

### 5.3 Fine-tuning a trained model on other structures

```bash
python tools/train_denoiser.py --frames data/new_structures.npz --load runs/kept/model.pt \
    --steps 20000 --lr 1e-3 --batch 8 --eval-every 1000 --seed 2 --device cuda --out runs/kept_ft1
```

What happens:

- The size of the network comes from the model file. `--hidden`, `--blocks`, `--rcut` and `--rbf` in the
  call do not count. A model trained with `--keep-layer` stays one, with its `--keep-sigma` and layer rule.
- Weights and averaged weights are loaded. The optimiser starts new: `--lr` is the highest learning rate,
  reached after 100 steps of warm-up, and it then falls along a cosine to a tenth over `--steps`.
- The new set is split anew into training and held-out structures with `--seed`.
- The old model file is not changed. The new one goes to `--out`, and its step counter is the old count
  plus the new steps.

Things to know:

- **A fine-tuning cannot be continued with `--resume`.** It has to finish in one job. For a long
  fine-tuning use several rounds, each with `--load` on the result of the round before and a new `--out`.
- We have not compared learning rates or step counts for fine-tuning yet. The value above is a starting
  point below the 3e-3 of the first training, not a tested recommendation. Watch the held-out loss in
  `train_log.csv`: with few new structures it stops falling early.
- The model forgets what it does not see. If the old structures still matter, put them into the new set
  together with the new ones: `--save-frames` accepts `--frames OLD.npz` together with
  `--poscar "new/*.vasp"`.
- The new structures must be of the kind the model can read: Ca, Si, Al, O and H, and for a `--keep-layer`
  model with layers that the rule finds (`--layer-stats`).

### 5.4 Generating structures

All of this is done with `--steps 0` and a model file. The data set is read to take cells and atom lists
of held-out structures as targets.

```bash
# for 32 held-out structures: generate, and for the first 8 also with the G(r) of the held-out structure as guidance
python tools/train_denoiser.py --frames data/relaxed_frames.npz --load runs/kept/model.pt --steps 0 \
    --sample 32 --guide 8 --sample-steps 300 --start-sigma 0.5 1.0 1.5 --seed 1 --device cuda --out runs/gen
```

- `--sample N`: for N held-out structures a structure is generated in the same cell with the same atoms
  (with a `--keep-layer` model: on the main layers of the held-out structure).
- `--guide M`: for the first M a second one from the same noise, guided by the X-ray G(r) of the heavy
  atoms of the held-out structure and by a penalty on atoms closer than `--guide-floor`.
- `--start-sigma S ...`: every held-out structure is also restored from itself after noise of S (A, rms
  per direction): only the reverse steps below that level are taken.

`RUN/samples.csv` has one line per structure and kind (held out, rattled, generated, guided, noised, from
S, guided from S): shortest distances, coordination of Si and Ca, Q fractions, the profile difference Rw of
G(r) against the target, and the distance from the held-out structure. `RUN/samples/*.vasp` are the
structures, heavy atoms only, with the oxygen written as the species `O`, `Oh` and `Ow`.

Starting from your own structures instead of held-out ones:

```bash
# restore given all-atom structures (noise of 0.25 and 0.5 A, then the reverse steps)
python tools/train_denoiser.py --load runs/kept/model.pt --restore A.vasp B.vasp --start-sigma 0.25 0.5 --out runs/restore

# the same, guided by the G(r) of another structure, or by a measured G(r)
python tools/train_denoiser.py --load runs/kept/model.pt --restore A.vasp --target B.vasp \
    --guided-only --start-sigma 0.25 --guide 1 --out runs/to_target
python tools/train_denoiser.py --load runs/kept/model.pt --restore A.vasp --target-gr sample.gr \
    --guided-only --start-sigma 0.25 --guide 1 --pdf-rmin 1 --out runs/to_measured
```

A measured curve is a text file with header lines `# key: value` (`qmax`; if known `qdamp`, `qbroad`,
`name`, `ca_si`) and then two columns, r (A) and G. The computed G(r) gets the Q_max, damping and
broadening of the measurement. Its scale is fitted, and of the peak widths, coherent domain sizes and
length scales given by `--gr-width`, `--gr-domain`, `--gr-delta2` and `--gr-stretch` the best combination
is used and named in the output.

### 5.5 Hydrogen, relaxation, molecular dynamics

Generated files hold heavy atoms and oxygen labels. Hydrogen is placed by rule (one H on every `Oh`, two
on every `Ow`):

```bash
python tools/protonate.py runs/h runs/gen/samples/gui_*.vasp
```

The result is a starting point for a relaxation, not a finished structure. With a DeePMD model in LAMMPS
(`lmp_relax.py` and `md_gr.py` accept Ca, Si, O and H, as the published CSH-MLP model has no Al):

```bash
python tools/lmp_relax.py prepare runs/relax --pb CSH-MLP.pb --steps 400,1500,500 --rounds 3 --md-steps 400 runs/h/*.vasp
for d in $(cat runs/relax/names.txt); do (cd runs/relax/$d && lmp -in in.lmp -log none -echo none > lmp.out 2>&1); done
python tools/lmp_relax.py collect runs/relax --csv runs/relax/relax.csv
```

The stages are: the structure as it comes, water and H only, all atoms, atoms and cell, a short run at
300 K. `relax.csv` has one row per structure and stage, and `runs/relax/structures/` holds the structure
after every stage.

G(r) of a structure averaged over a run at temperature, against measured curves:

```bash
python tools/md_gr.py prepare runs/md --pb CSH-MLP.pb --copies 1 --steps 24000 --settle 4000 --dump-every 100 --npt 1.01325 --temp 300 runs/relax/structures/NAME__cell.vasp
for d in $(cat runs/md/names.txt); do (cd runs/md/$d && lmp -in in.lmp -log none -echo none > lmp.out 2>&1); done
python tools/md_gr.py collect runs/md --curves sample.gr
```

For structures with other elements, or to avoid LAMMPS, run the MD with MACE instead (section 6.1) after
converting the file, for example `ase convert runs/h/gui_00.vasp start.extxyz`.

### 5.6 Checks and other helpers

```bash
python tools/analyze.py --pdf --out runs/gen/table.csv runs/relax/structures/*__cell.vasp   # observables of finished structures
python tools/eval_models.py "CSH dataset/validation" errors.csv published=CSH-MLP.pb       # errors of DeePMD models (needs deepmd)
python tools/xcheck_pdf.py quartz portlandite chains                                       # G(r) operator against diffpy (needs diffpy.srreal)
```

Starting structures from other sources:

```bash
# pyCSH or CASHgen over a grid of compositions (give the folder of their source; --kind pycsh for pyCSH)
python tools/make_structures.py --src external/CASHgen --out runs/cashgen --casi 0.9,1.2,1.5,1.8 --alsi 0,0.1 --wsi 1.0 --shape 2,2,2 --nsamples 3

# mineral CIF files to heavy-atom structures with oxygen labels, then hydrogen
python tools/minerals.py runs/minerals tobermorite.cif --min-length 10 --min-heavy 100
python tools/protonate.py runs/minerals_h runs/minerals/*.vasp

# put the main layers at a given distance (a start for --restore)
python tools/set_spacing.py runs/spacing --distance 11.0 A.vasp
```

## 6. MACE

All commands of this section run in environment B. MACE-MH-1 is the foundation model that the MACE
documentation currently recommends as default. Its file is downloaded at the first use. It is distributed
under the Academic Software Licence (section 10).

**MACE is run through ASE here.** The model is loaded as an ASE calculator (`mace.calculators.mace_mp`,
for a foundation model or for a model file), the D3 correction is the ASE calculator of torch-dftd, and
structures are read, relaxed and written with ASE. Only the time integration of the MD is a loop of its
own in `mace_md.py` (section 6.1), not one of the MD classes of ASE: it holds the Langevin thermostat,
the scaling of the three cell lengths and the restart files. LAMMPS is not involved. MACE can also be run
in LAMMPS, see [MACE in LAMMPS](https://mace-docs.readthedocs.io/en/latest/guide/lammps.html) and
[MACE in LAMMPS with ML-IAP](https://mace-docs.readthedocs.io/en/latest/guide/lammps_mliap.html) in the
MACE documentation. We have not used that route.

The same potential in an ASE script of your own, with the optimiser and the thermostat of ASE:

```python
import torch
from ase import units
from ase.calculators.mixing import SumCalculator
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.optimize import LBFGS
from mace.calculators import mace_mp
from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator

atoms = read("start.extxyz")                 # any periodic structure that ASE reads

# the potential: MACE-MH-1 with its PBE head, plus D3(BJ) for PBE
mace = mace_mp(model="mh-1", head="omat_pbe", default_dtype="float64", device="cuda")
d3 = TorchDFTD3Calculator(device="cuda", damping="bj", xc="pbe", cutoff=40.0 * units.Bohr,
                          dtype=torch.float64)
atoms.calc = SumCalculator([mace, d3])

# one evaluation
print("energy (eV):", atoms.get_potential_energy())
print("largest force component (eV/A):", abs(atoms.get_forces()).max())
print("stress (eV/A^3, tension positive):", atoms.get_stress(voigt=False))

# relaxation of the positions in a fixed cell
LBFGS(atoms, logfile="relax.log").run(fmax=0.05, steps=200)
write("relaxed.extxyz", atoms)

# MD in a fixed cell at 300 K with the Langevin thermostat of ASE: 2000 steps of 0.5 fs
MaxwellBoltzmannDistribution(atoms, temperature_K=300)
md = Langevin(atoms, 0.5 * units.fs, temperature_K=300, friction=0.01 / units.fs)
md.attach(lambda: write("md.extxyz", atoms, append=True), interval=100)
md.run(2000)
```

- The two calculator lines are the calls that `mace_md.py` makes, and those ran on a cluster. The rest of
  this example was run with stand-in calculators only (ASE 3.22).
- A model with several heads needs `head`. Without it MACE looks for a head called `Default` and stops if
  there is none. A wrong name only gives a warning, and the last head of the model is used.
- `default_dtype="float64"` is the safe choice for a relaxation. For MD, `float32` is much faster (table
  in section 6.1), and `enable_cueq=True` in `mace_mp` switches on the cuEquivariance kernels.
- For a model file, give its path as `model`. Leave `d3` out and set `atoms.calc = mace` if the DFT data
  of the model already contain a dispersion correction (section 6.3).
- `mace_mp(..., dispersion=True)` returns such a sum by itself. We have not used that form.
- The MACE documentation has an ASE example of its own:
  <https://mace-docs.readthedocs.io/en/latest/guide/ase.html>.

### 6.1 Molecular dynamics with a foundation model

A first check that is light enough for a CPU (a small water box: calculator, stress against numerical
strain derivatives, a few MD steps):

```bash
python mace/mace_md.py tiny --out runs/tiny --device cpu
```

Memory and speed of one setting on your structure, before a long run:

```bash
python mace/mace_md.py bench --xyz start.extxyz --out runs/bench --dtype float32 --cueq
```

A run: 100 relaxation steps at fixed cell, then MD at 300 K and 1 atm with a time step of 0.5 fs:

```bash
python mace/mace_md.py run --xyz start.extxyz --out runs/md300 --steps 40000 --temp 300 \
    --model mh-1 --head omat_pbe --dtype float32 --cueq --max-seconds 20000
python mace/mace_md.py analyse --run runs/md300
```

- `--xyz` is any file that ASE reads (extended XYZ, POSCAR, CIF, ...), with a periodic cell.
- `--model` is a keyword of `mace.calculators.mace_mp` (`mh-1` is MACE-MH-1) or the path of a model file.
  `--head` names the head of a model with several heads. MACE-MH-1 has, among others, `omat_pbe`,
  `matpes_r2scan` and `omol`. For a model with one head give `--head none`.
- D3(BJ) dispersion for PBE is added through torch-dftd unless `--no-d3` is given. The neighbour list of D3
  is kept between steps (`--d3-skin`), which makes D3 about twenty times cheaper than rebuilding it.
- Thermostat: Langevin (BAOAB), `--tau-t` in fs. Cell: every `--baro-every` steps each of the three cell
  vectors is scaled by its own factor from the mean pressure along its axis; the angles are kept.
  `--baro-rate 0` keeps the cell fixed.
- The run is restartable. `OUT/restart.npz` is written every `--restart-every` steps and when
  `--max-seconds` is used up. The same command again goes on from there. `--fresh` starts over.
- The run stops as unstable when the temperature passes 3000 K or the volume changes by more than 40 %.

Files of a run: `start.extxyz` (after the relaxation), `traj.extxyz`, `thermo.csv` (temperature, energy,
cell lengths, volume, pressure and shear components), `last.extxyz`, `status.json`, and after `analyse`
`analysis.json` with averages over the quarters of the run and the bonding in the stored frames (Si-O
network, water, hydroxyl). `d002` in the output is half of the cell height along the normal of the a-b
plane, which is the layer distance of a cell with two layers along c. With `--cells NX NY` the analysis
prints a and b per unit cell of a supercell.

Speed and memory for a cell of 1,664 atoms on one RTX 4090 (MACE-MH-1, head `omat_pbe`, with D3):

| Setting | Time per MD step | GPU memory |
|---|---|---|
| float32, cuEquivariance kernels | 0.17 s | 3.6 GB |
| float32, plain | 0.40 s | 12.4 GB |
| float64, cuEquivariance kernels | 0.53 s | 7.1 GB |
| float64, plain | 1.18 s | 24.8 GB |

The forces of the four settings agree: against float64 plain, the kernels differ by 2e-8 eV/A (rms) and
float32 by 4e-5 eV/A (rms). We ran production in float32 with the kernels.

### 6.2 Heating and cooling

A second call of `run` with a larger `--steps` continues the run, also at another `--temp`. A schedule
is a chain of such calls, which `anneal_md.sh` makes:

```bash
XYZ=start.extxyz OUT=runs/anneal \
SCHEDULE="300:4000 1500:40000 1200:8000 900:8000 600:8000 300:20000" \
MD_OPTS="--model mh-1 --head omat_pbe --dtype float32 --cueq" bash mace/anneal_md.sh
```

Each entry is `TEMPERATURE:STEPS`. Cooling is a staircase of entries. Called again after an interrupted
job, the script goes on where the run stopped. The numbers above are placeholders: we have not run a
schedule with MACE yet, and the temperatures and times that give a sound amorphous structure have to be
found for each material. A foundation model that was not fine-tuned can fail at high temperature, so check
the bonding in `analysis.json` (broken water, Si that is not four-coordinated) before using such frames.

### 6.3 DFT frames to MACE training files

```bash
# from DeePMD npy systems
python mace/make_extxyz.py --out data/mace --deepmd DFT_ROOT

# from outputs that ASE reads (OUTCAR, vasprun.xml, extended XYZ with results, ...)
python mace/make_extxyz.py --out data/mace --ase run1/OUTCAR run2/OUTCAR --split block
```

This writes `train.xyz`, `valid.xyz`, `test.xyz` and `summary.csv` into `data/mace`, and prints the
elements in the form that `--atomic_numbers` wants.

- Labels are stored as `REF_energy`, `REF_forces` and, if the input has it, `REF_stress` (eV/A^3). ASE
  keeps the names `energy`, `forces` and `stress` for calculator results, so MACE asks for other names.
- Stress sign: ASE and MACE use stress = (dE/d strain)/V, positive under tension. A DeePMD virial is
  converted with stress = -virial / volume. A test checks both paths against a numerical strain
  derivative.
- Energy: where a file has two energies (VASP), the one that is consistent with the forces is taken.
- Split: with `--split group` (default) all frames of one system or file go into the same part, so that
  the test set has compositions the training has not seen. This needs at least three systems or files.
  `--split block` takes the last frames of each system or file for validation and test, which fits a few
  long trajectories. `--split frame` is a random split of single frames. `--valid-fraction` and
  `--test-fraction` set the sizes (0.1 each).
- `--max-force F` leaves out frames with a larger force, `--stride N` takes every N-th frame.
- All frames of one training file must come from one DFT setting (functional, pseudopotentials, cutoff,
  dispersion). If the DFT has no dispersion correction, the fine-tuned model has none either: then add D3
  in MD as before. If the DFT includes D3, run MD with `--no-d3`.

### 6.4 The foundation model on your frames, before any training

```bash
mace_eval_configs --configs data/mace/test.xyz --model MODEL.model --output runs/eval_test.xyz \
    --head omat_pbe --compute_stress --device cuda --default_dtype float64
python mace/compare_extxyz.py runs/eval_test.xyz --by source --csv runs/eval_test.csv
```

`mace_eval_configs` wants the path of a model file. For MACE-MH-1 that is `mace-mh-1.model` from the
release page (section 10); `mace_mp` keeps its own download in a cache folder, usually `~/.cache/mace`.
`compare_extxyz.py` prints the errors of energy (per atom), forces and stress. The energy error is given
twice: as it is, and after one constant per element is fitted. A DFT code usually has another zero of
energy than the data of the foundation model, so the first number can be very large and says little. The
second number, the forces and the stress show how far the model is from your DFT. The constants per
element are what the reference energies (E0s) of a fine-tuning have to absorb.

The same two commands after a fine-tuning give the before and after comparison on the same test frames.

### 6.5 Fine-tuning a foundation model

**Not run by us yet.** `finetune_mace.sh` builds the `mace_run_train` command from the MACE documentation
(pages "Fine-tuning Foundation Models", "Fine-tuning Guidance" and "Multihead Replay Finetuning") and from
the source of mace-torch 0.3.17. The documentation calls fine-tuning experimental. Print the command first
and compare it with `mace_run_train --help` of your version:

```bash
DRY=1 TRAIN=data/mace/train.xyz VALID=data/mace/valid.xyz TEST=data/mace/test.xyz bash mace/finetune_mace.sh
```

Plain ("naive") fine-tuning, all weights train on your frames:

```bash
TRAIN=data/mace/train.xyz VALID=data/mace/valid.xyz TEST=data/mace/test.xyz \
NAME=mace_ft OUT=runs/mace_ft FOUNDATION=mh-1 FOUNDATION_HEAD=omat_pbe \
LOSS=stress EPOCHS=10 bash mace/finetune_mace.sh
```

Fine-tuning with replay ("multihead"): frames from the data of the foundation model train along in a second
head, so that the model stays close to what it was.

```bash
TRAIN=data/mace/train.xyz VALID=data/mace/valid.xyz TEST=data/mace/test.xyz \
NAME=mace_ft_replay OUT=runs/mace_ft_replay FOUNDATION=mh-1 FOUNDATION_HEAD=omat_pbe \
REPLAY=omat REPLAY_SAMPLES=10000 ATOMIC_NUMBERS="[1, 8, 14, 20]" bash mace/finetune_mace.sh
```

Settings are environment variables. The full list is at the top of the script. The main ones:

| Variable | Default | Meaning |
|---|---|---|
| `FOUNDATION` | `mh-1` | keyword or file of the foundation model |
| `FOUNDATION_HEAD` | `omat_pbe` | head to start from; take the one whose DFT setting is nearest to yours; empty for a model with one head |
| `E0S` | `estimated` | reference energies of the atoms; better: energies of isolated atoms from your DFT setting, as `"{1: -13.6, 8: -432.1}"` or a JSON file; not `average` |
| `LOSS` | `weighted` | `weighted`: energy and forces; `stress`: with the stress (needs `REF_stress`); use it if the cell is free in your MD |
| `LR`, `EMA_DECAY`, `CLIP_GRAD` | 0.001, 0.999, 1.0 | the values the documentation recommends for plain fine-tuning |
| `EPOCHS`, `BATCH` | 10, 2 | |
| `REPLAY` | empty | a file with frames of the data of the foundation model, or `mp`, `omat`, `matpes_pbe`, `matpes_r2scan` |
| `REPLAY_SAMPLES`, `REPLAY_SELECT` | 10000, `fps` | how many replay frames and how they are chosen |
| `RESTART` | 1 | go on from the last checkpoint in `OUT` if there is one |

Points taken from the documentation, which we pass on without having tested them:

- Recommended starting values: plain fine-tuning with learning rate 1e-3, EMA decay 0.999, gradient
  clipping 1.0; multihead with learning rate 1e-4 and EMA decay 0.9999; weight decay 0.
- Plain fine-tuning is cheaper and can be less stable in MD. Replay is described as the more stable one
  and costs several times more.
- With `REPLAY`, MACE uses its "universal" loss and sets the learning rate itself, so `LOSS` and `LR`
  have no effect.
- An energy error of the training set above about 500 meV per atom at the start of a fine-tuning points
  to wrong reference energies (E0s). Fix them before training.
- Judge a fine-tuned model by what it is for: run MD with it (section 6.6) and look at the stability
  under a temperature ramp and at structural quantities, not only at the error table.

Output in `OUT`: `NAME.model` and `NAME_compiled.model`, the folders `checkpoints`, `logs` and
`results`. The log ends with the error tables on the training, validation and test frames.

### 6.6 Using a fine-tuned or trained model in MD

```bash
python mace/mace_md.py run --xyz start.extxyz --out runs/md_ft --steps 40000 --temp 300 \
    --model runs/mace_ft/mace_ft.model --head none --dtype float32 --cueq
```

- After plain fine-tuning the model has one head: `--head none`.
- After fine-tuning with replay the model has two heads, the fine-tuned one (`Default`) and the replay
  head (`pt_head`). Give `--head Default`. The spelling matters: if the name given is not in the model,
  the MACE calculator only warns and takes the last head. The driver prints the heads of the model and
  the one in use at the start of a run, so check that line. (This line was added after our runs with
  MACE-MH-1 and has not been run with MACE yet.)
- D3: see the note on dispersion in section 6.3.

### 6.7 Training a MACE model from scratch

**Not run by us yet.** For a large data set of your own, or for a small fast model. With a few thousand
frames or fewer, fine-tuning is usually the better start.

```bash
DRY=1 TRAIN=data/mace/train.xyz bash mace/train_mace.sh        # prints the command
TRAIN=data/mace/train.xyz VALID=data/mace/valid.xyz TEST=data/mace/test.xyz \
NAME=mace_scratch OUT=runs/mace_scratch HIDDEN="128x0e + 128x1o" RMAX=5.0 \
LOSS=stress EPOCHS=300 bash mace/train_mace.sh
```

The command follows the training page of the MACE documentation: learning rate 0.01, EMA decay 0.99, and
for the last quarter of the epochs a second stage with a larger weight on the energy. `E0S=average` fits
the reference energies to the training set; energies of isolated atoms from your DFT setting are better.
The documentation suggests about 200,000 gradient steps in all (epochs x frames / batch size).

## 7. How the parts fit together

The scripts are meant for a loop of this kind:

```
starting structures          minerals.py, make_structures.py, set_spacing.py, or files of your own
        |
MD with a MACE model         mace_md.py, anneal_md.sh                 -> frames
        |
DFT on selected frames       your DFT code (not part of this repository)
        |
training files               make_extxyz.py, compare_extxyz.py
        |
better potential             finetune_mace.sh (or train_mace.sh)      -> back to MD
        |
relaxed structures           train_denoiser.py --save-frames
        |
diffusion model              train_denoiser.py (training, or --load for fine-tuning)
        |
new structures               train_denoiser.py --steps 0 ..., protonate.py, relaxation, analyze.py
        |
selection for DFT            (not part of this repository)            -> back to DFT
```

What we have run so far are the two ends: the diffusion model on the public C-S-H set with a DeePMD model
for relaxation and MD, and MD with MACE-MH-1 as it is. The loop as a whole, the fine-tuning of MACE and
the selection of structures for DFT are still to be done.

## 8. Cluster jobs

`jobs/` has three Slurm templates. Set the `#SBATCH` lines (partition, GPU request, time) and the line
that activates the environment, then submit from the top folder of the repository:

```bash
FRAMES=data/relaxed_frames.npz RUN=runs/base sbatch jobs/train_nn.slurm
XYZ=start.extxyz OUT=runs/md300 STEPS=40000 TEMP=300 sbatch jobs/mace_md.slurm
TRAIN=data/mace/train.xyz VALID=data/mace/valid.xyz TEST=data/mace/test.xyz OUT=runs/mace_ft sbatch jobs/mace_finetune.slurm
```

The first two stop by themselves before the time limit. All three go on when they are submitted again
with the same settings (the MACE training from its last checkpoint). What our runs needed on one RTX 4090:
4 cores and 8 GB of host memory for the diffusion model, 8 cores and 16 GB for MD with MACE. The memory
and time in `mace_finetune.slurm` are a first guess.

## 9. Known limits

- **Elements.** The diffusion model knows Ca, Si, Al and O, with H through the oxygen labels, and its
  condition is Ca/Si, Al/Si, H2O/Si and density. Structures with other elements (alkali ions, for example)
  need an extension of the element list and the condition (`cshdiff/heavy.py`), of the formal charges and
  the hydrogen placement (`cshdiff/protonate.py`), of the scattering factors (`cshdiff/elements.py`) and
  of the layer rule (`cshdiff/parts.py`), and then a new training.
- **What the model generates well.** The mode we rely on is `--keep-layer`, where the main layers are
  given and the model generates what is between them. Generating all heavy atoms of a structure from
  uniform noise has not given reliable structures with the training set we have, so treat such samples as
  tests of the model.
- **Cutoff.** The messages of the network have no smooth cutoff: the radial functions go to zero at
  `--rcut`, but the radial network and the attention weights do not, so the output changes by a small jump
  when a neighbour crosses the cutoff. We have not measured what this costs in a trained model.
- **Corrector.** `--corrector` is not adapted to `--keep-layer`: its step is one number for all atoms and is
  set by the layer atoms, which makes it far too small for the atoms between the layers, and it moves the
  layer atoms, which the reverse steps leave in place above `--keep-sigma`. Leave it at 0 with such a model.
  None of our runs on C-S-H structures used the corrector.
- **Fine-tuning of the diffusion model** is tested only with a small network, and it cannot be resumed
  (section 5.3).
- **MACE.** We have only run MD at 300 K with MACE-MH-1 as it is. Fine-tuning, training from scratch and
  the heating schedule are not run. The option names belong to mace-torch 0.3.17 and can change.
- **Stress labels.** The public C-S-H set has none. A fine-tuning that should improve the cell needs DFT
  frames with stress.
- **LAMMPS helpers.** `lmp_relax.py` and `md_gr.py` accept Ca, Si, O and H only.
- **Hydrogen by rule** gives a starting point. It does not search for the best hydrogen-bond network, so
  a relaxation has to follow.

## 10. References and licences of what is used

No licence has been chosen for this repository yet.

- CSH-MLP data set and potential for C-S-H: <https://doi.org/10.6084/m9.figshare.33277095>. See the record
  for its terms of use.
- MACE: I. Batatia et al., "MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and
  Accurate Force Fields", NeurIPS 2022. Code: <https://github.com/ACEsuit/mace> (MIT licence).
  Documentation: <https://mace-docs.readthedocs.io>.
- MACE-MH-1: I. Batatia et al., "Cross Learning between Electronic Structure Theories for Unifying
  Molecular, Surface, and Inorganic Crystal Foundation Force Fields", arXiv:2510.25380 (2025). Model files:
  <https://github.com/ACEsuit/mace-foundations/releases/tag/mace_mh_1>, distributed under the Academic
  Software Licence (ASL). Read its terms before any use outside academic research.
- Fine-tuning recommendations: T. L. Tompa et al., "Fine-tuning MLIP foundation models: strategies for
  accuracy and transferability", arXiv:2606.12704 (2026), and
  <https://mace-docs.readthedocs.io/en/latest/guide/finetuning_guidance.html>.
- D3 dispersion on the GPU: torch-dftd, <https://github.com/pfnet-research/torch-dftd> (MIT licence).
- e3nn: M. Geiger and T. Smidt, "e3nn: Euclidean Neural Networks", arXiv:2207.09453 (2022).
- DeePMD-kit: J. Zeng et al., J. Chem. Theory Comput. 21, 4375 (2025). Code:
  <https://github.com/deepmodeling/deepmd-kit> (LGPL-3.0).
- pyCSH: Z. Casar et al., "pyCSH: Automated atomic-level structure generation of bulk C-S-H and
  investigation of their intrinsic properties", Cem. Concr. Res. 183, 107593 (2024). Code:
  <https://github.com/hegoimanzano/pyCSH> (GPL, version 2 or later).
- CASHgen: <https://github.com/l98y3j26/CASHgen> (GPL-2.0). `tools/make_structures.py` calls pyCSH and
  CASHgen from a copy of their source that you provide. This repository contains none of their code.
- X-ray form factors: D. Waasmaier and A. Kirfel, Acta Cryst. A51, 416 (1995). Neutron scattering lengths:
  V. F. Sears, Neutron News 3, 26 (1992).
- The measurement settings used as defaults in `tools/xcheck_pdf.py` are those of S. Grangeon et al.,
  J. Appl. Cryst. 50, 14 (2017).
- The mineral structures in `tests/mineral_cifs.py` are entries of the Crystallography Open Database, with
  their sources given in the file.
