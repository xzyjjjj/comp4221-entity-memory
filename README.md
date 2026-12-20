# Entity Memory in Video Diffusion

COMP4221 course project. The small CPU workflow checks the report against saved measurements. The separate research tree contains the generation, training and evaluation code for inspection and use with an appropriate model deployment.

## Check the results on a CPU

From the extracted archive root, use Python 3.12 and a fresh environment.

    python3.12 -m venv .venv
    . .venv/bin/activate
    python -m pip install -r requirements.txt
    python -B replay.py

On Windows, create the environment with `py -3.12 -m venv .venv` and use `.venv\Scripts\python.exe` in place of `python` in the last two commands. No model, GPU, remote service or account is used by replay.py. It reads local files without modifying them. Compare the output with expected.txt. A failed numerical comparison raises an exception.

| Report | Saved evidence and computation |
| --- | --- |
| Table 1 | records/foreground contains the split lists, histories and frame-level pixel counts. Check the corresponding person-mask hashes, pool each video's five frames and average IoU over videos with people. |
| Table 2 | records/instance contains 100 paired prediction and truth NPZ files. Recompute native-pixel overlaps, Hungarian matches, PQ and nearby merges with the original instance_utils.py. The truth arrays store counts per 8-pixel cell. |
| Table 3 | records/temporal/retrieval.json includes validation and test queries. Filter by the standard test IDs and count unusable predicted pairs as failures. The two crossing clips use external_results.json. |
| Table 4 | Rebuild a contingency matrix from frame-level matches and assign tracks once per clip. Recount consecutive switches, report clip 03 separately and break IDTP down by scene. Ground-truth instance totals and detection matches are recorded inputs. |
| Table A2 | Use the original token indices and manual ROI, then check every planned rank, layer, step and bias against records/intervention/reads. Average the logged mean video-query attention weights. Door outcomes are archived visual judgments. |
| Appendix B | Pool per-person propagation outputs. Read elapsed training timers, peak memory and records/seconds.json. Each generation job used four GPU slots. The instance timer is cumulative. |

The main results are 81.98% foreground IoU, 63.70% to 72.01% PQ and 75.00%, 87.21%, 85.47% standard IDF1. In 03_occlusion_s250117 both appearance methods record zero switches, even though the recent bank loses three correct assignments. The switch metric ignores gaps. The crossing set is deliberately selected. Its two videos cannot estimate population performance.

For the vehicle study, all twelve archived target request objects were equal before deduplication. See research/src/minimax_kv_dose_20261027/request_segment2.json and the shared entry image under src/minimax_car_hidden_seats. The request specifies continuity but leaves the clothing-to-door mapping implicit. Only clean_early_l24_b4 was judged to restore both evaluated roles. The visual comparisons are in records/intervention. Numeric replay cannot independently certify that judgment. The archive retains the attention-mass fields of memory-read events and omits invalid second-round residual diagnostics.

## Optional research workflow on Linux

Use this only to inspect or rebuild the original pipeline with compatible assets. It requires substantially more hardware and storage than replay. From the archive root, choose a fresh path without spaces.

    python stage.py /work/entity4221
    python -m pip install -r requirements-training.txt
    cd /work/entity4221
    PEOPLE=data/minimax_people_transfer_20261025
    FG=data/minimax_person_readout_20261026/code
    INST=src/minimax_instance_branch_20261026
    TEMP=src/minimax_temporal_memory_20261027
    DOSE=src/minimax_kv_dose_20261027

stage.py expands @ROOT@ in a new copy of the scripts and protocols, prepares folders, and checks Python syntax and JSON. It does not launch any services. The records directory remains separate. The optional requirements describe the analysis stack, not a lock of the original server. Use a CUDA-compatible PyTorch build. The reporting utilities also use FFmpeg/ffprobe, DejaVu Sans and DroidSansFallbackFull. SAM 2 is only needed to create new crossing proposals. The archived masks and review records are provided.

### Inputs and generation

The original deployment used Python 3.12, PyTorch 2.11.0+cu130, SGLang 0.5.17 and RTX 4090 D GPUs. Provide a matching MiniMax-H3-capable SGLang environment at runtime/envs/minimax_h3 with the cu13 libraries in its Python 3.12 site-packages, and a licensed MiniMax-H3 model directory at models/MiniMax-H3 including FL2VA. See records/intervention/source_integrity.json for backend and transformer configuration hashes. The exact weight revision was not recorded. The command selects the FL2VA variant with TP=4, VAE CPU offload, no compilation, no explicit quantizer and no adapter. A stock install may lack the local hooks' expected interfaces.

The following commands are optional and expensive. Each pair uses two concurrent four-GPU services on devices 0–3 and 4–7. The primary plan retains all 150 prompt requests for provenance. The packaged launcher filters to the 118 annotated IDs and skips completed jobs. The old calendar cutoff can be replaced by setting RUN_DEADLINE to a timezone-aware ISO timestamp. Run the expansion workers together because of the startup checks.

    python "$PEOPLE/generate.py" --worker 0 &
    python "$PEOPLE/generate.py" --worker 1 &
    wait
    python "$PEOPLE/expansion_20261026/generate.py" --worker 0 &
    python "$PEOPLE/expansion_20261026/generate.py" --worker 1 &
    wait

### Readout and association

These steps require the original matching keyframes and layer24_step48.generated.pt captures in each clips/ID directory. The 590 frame hashes and labels are under annotations. New renders may differ. Do not reuse old labels on different frames. The original checks intentionally reject hash mismatches. The 60-clip expansion is only needed for the external evaluation. Split seed is 20261026 and head seed is 42.

    python "$FG/prepare_training.py"
    CUDA_VISIBLE_DEVICES=0 python "$FG/train_readout.py" --gpu 0
    CUDA_VISIBLE_DEVICES=0 python "$INST/run_instance.py" --gpu 0
    CUDA_VISIBLE_DEVICES=0 STANDARD_ONLY=1 python "$TEMP/run.py"
    CUDA_VISIBLE_DEVICES=0 python "$TEMP/external_crossing.py" evaluate

STANDARD_ONLY stops after the main benchmark before the separate historical vehicle analysis. The research copy permits a single visible device instead of requiring a particular physical device number. The clustering import is deferred until training or clustering is requested. Scoring rules are unchanged.

### Vehicle K/V study

src/minimax_kv_memory_20261027 contains the first capture and alignment implementation. The dose study uses the request files, hooks, round plans, align_multi.py and prepare_clean_memory.py in the DOSE folder. The target entry point is `DOSE_PLAN="$DOSE/round3.json" python "$DOSE/run.py"` after the corresponding aligned multi-layer and clean banks have been built. The original position probe, activation caches, bank shards, model weights, full videos and trained checkpoints are outside this package. Without those assets the generation commands are reference instructions only. The CPU replay is the tested reproducibility path.

The original studies used synthetic scenes and assisted draft labels. No new training, generation or visual scoring was performed for this package. ChatGPT and Codex assisted with organization, verification and manuscript preparation.
