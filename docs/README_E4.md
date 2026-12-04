# E4 World Model → Meta decoder | validazione multi-traiettoria

I file vanno copiati dentro `/mnt/beegfs/a.cuciniello9/vjepa2_decoder` mantenendo le sottocartelle `scripts/` e `slurm/`.
**Non modificano i pesi**. Usa un solo checkpoint E4 (ultimo tra `checkpoint_A` e `checkpoint_B`) e due videocamere RGB reali del PKL.

## Prima di eseguire

Nel login node individua la directory da cui era lanciato il training offline E4 (`VLA_REPO`): deve contenere `src/` con il LeRobot modificato e `checkpoints/E4/`. Esempio di ricerca *limitata*:

```bash
cd /percorso/al/tuo/vla-jepa-workspace
pwd
ls -l checkpoints/E4/checkpoint_{A,B}/checkpoint_meta.json
```

Assicurati che la stessa directory, o una sua installazione editable, sia quella in cui il training ha utilizzato la correzione in `modeling_vla_jepa.py`.

## Esempio: due episodi interi di task 01

```bash
cd /mnt/beegfs/a.cuciniello9/vjepa2_decoder
mkdir -p logs
export VLA_REPO="/PERCORSO/REALE/vla-jepa-workspace"   # sostituisci con il pwd di training
export E4_ROOT="$VLA_REPO/checkpoints/E4"
export E4_TASKS="1"
export MAX_EPISODES=2
export MAX_WINDOWS=0
export WINDOW_STRIDE=2
export RUN_NAME="E4_task01_2traj"
sbatch --export=ALL slurm/e4_reconstruction.sbatch
```

## Tutti i PKL, tutti i task

```bash
export VLA_REPO="/PERCORSO/REALE/vla-jepa-workspace"
export E4_ROOT="$VLA_REPO/checkpoints/E4"
export E4_TASKS=all
export MAX_EPISODES=0
export MAX_WINDOWS=0
export WINDOW_STRIDE=2
export RUN_NAME="E4_all"
sbatch --export=ALL slurm/e4_reconstruction.sbatch
```

La **fase E4** conserva la posizione `HF_HOME` del tuo ambiente di training (se impostata), mentre nella **fase decoder** il job usa `DECODER_HF_HOME` o `$WORKDIR/hf_cache`, come nello SLURM precedente.

**Smoke test di una sola finestra** (da lanciare come job separato, con nome distinto):

```bash
export E4_TASKS=1 MAX_EPISODES=1 MAX_WINDOWS=1 RUN_NAME=E4_smoke
sbatch --export=ALL slurm/e4_reconstruction.sbatch
```

Puoi scegliere un PKL preciso impostando `E4_EPISODE=/mnt/beegfs/a.cuciniello9/datasets/robotic/vla_jepa_offline_merged/task_01/scripted_traj_000.pkl` prima di `sbatch`.

Opzioni ambientali: `E4_BATCH_SIZE=1`, `POSTFILTER=bilateral|median|none`, `SAVE_WM_PNGS=1` (se vuoi PNG di ogni predizione, anche raw), `MAX_ENCODER_MAE=0.05` (soglia di controllo di compatibilità), `OVERWRITE=1` (ricomputa i latenti). Per rieseguire in modo indipendente usa sempre un nuovo `RUN_NAME`. Con lo stesso nome, l'estrattore riprende le finestre già salvate e il renderer salta gli episodi completati (purché configurazione e output siano compatibili); cambiando filtro o checkpoint verranno rigenerati i risultati.

## Output

```
outputs/e4_validation/E4_task01_2traj/
├── latents/task_01/scripted_traj_000/
│   ├── manifest.json
│   ├── front_rgb/000000.png ...
│   ├── gripper_rgb/000000.png ...
│   └── window_000000.pt ...
└── results/
    ├── task_01/scripted_traj_000/
    │   ├── comparison_h1.mp4       # un passo futuro (coppia successiva)
    │   ├── comparison_h2.mp4       # due passi, dato il contesto teacher-forced
    │   ├── comparison_h3.mp4
    │   ├── contact_sheet_h1.png ...
    │   ├── metrics.csv
    │   └── summary.json
    ├── all_metrics.csv
    └── all_summary.json
```

Ogni pannello contiene, nella riga superiore, coppia frontale presente, camera gripper presente, ricostruzione V-JEPA2 oracle presente; nella riga inferiore, coppia frontale GT futura, ricostruzione V-JEPA2 oracle futura, ricostruzione WM futura. I frame GT hanno risoluzione 224 originale, ingranditi a 256 solo per visualizzazione.

## Significato delle tre ricostruzioni e delle metriche

- `D(V-JEPA2)` è il controllo oracle fatto sul **video completo di otto frame**, come nel training originale del decoder: NON è causale, e **non viene fornito al WM**. I suoi latenti sono confrontati numericamente con quelli teacher della policy E4; se la differenza media supera `MAX_ENCODER_MAE`, il rendering si ferma.
- `D(E4 WM)` decodifica **separatamente ciascun orizzonte**, conservando le 4 posizioni temporali previste dal decoder: per h1 `[S0 causale, pred(S1), pred(S1), pred(S1)]`; per h2 `[S0, pred(S1), pred(S2), pred(S2)]`; per h3 `[S0, pred(S1), pred(S2), pred(S3)]`. Il padding ripete l'ultima predizione consentita, anziché introdurre predizioni di step successivi che (nel teacher forcing) sono condizionate da GT più recenti. Questo evita leakage *attraverso l'attenzione temporale del decoder*, con il compromesso di una distribuzione di input temporalmente ripetuta. Il predictor riceve come contesto soltanto i prefissi 2/4/6 frame di V-JEPA2, per ogni vista, e i token di Qwen calcolati dalle immagini iniziali e dal prompt.
- `latent_l1_pred_future`: predizione vs target teacher dell'E4; `latent_l1_persistence_future`: mantenere lo stato causale presente come previsione; `latent_gain_l1` positivo significa che il WM batte la persistence baseline.
- `rgb_mse_wm_future` e `rgb_mse_wm_present`: confrontano la **stessa predizione RGB** rispettivamente con GT futura/presente. `wm_future_advantage = MSE_presente - MSE_futuro`: positivo indica predizione più simile al futuro in pixel-space (non prova causalità fisica).
- `rgb_mse_oracle_future`: fedeltà del decoder sullo stato reale futuro. Il filtro `bilateral`/`median` è **solo visuale**, non usato nelle metriche; i tensori originari sono conservati nei file `latents/`.

**Importante:** è una valutazione one-step teacher-forced con contesti causali, *non* un rollout autoregressivo di tre stati generati. Le predizioni ai tre orizzonti usano stati GT presenti nel contesto nelle posizioni appropriate. La coppia futura viene confrontata con il secondo frame del tubelet (`+3/+5/+7` dalla finestra iniziale).

**Attenzione al carico**: con `WINDOW_STRIDE=2` ogni traiettoria produce molte finestre; si richiamano 3 volte V-JEPA2 su prefissi, più una passata full clip, più Qwen e il WM. I file temporanei dei latenti sono piuttosto grandi (tre tensori per finestra, FP16). Per liberare spazio puoi eliminare la cartella `latents` **solo dopo** che l'output `results` è stato verificato.

## Limitazioni e controlli

Questi script sono stati verificati sintatticamente, ma **non possono essere testati end-to-end qui**, perché i checkpoint e gli ambienti CUDA/LeRobot risiedono sul cluster. Il primo smoke test serve a confermare l'esecuzione reale, l'allocazione memoria e le interfacce dei package. Se il confronto fra embedding LeRobot e HF segnala incompatibilità, non disabilitare il controllo senza verificare preprocessing e checkpoint.
