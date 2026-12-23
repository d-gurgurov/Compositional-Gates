# Contextual Compositional Steering

Code for jointly trained gates that adapt the strength of fixed steering directions to the hidden state, for composing language and behaviour steering.

```bash
pip install -r requirements.txt
```

Run everything from the repo root. Models are set with `MODEL=<hf-id>` (or `MODELS="<id> <id>"` for `run-single.sh` / `run-double.sh`). Results go to `runs/<model>/`. Re-running a script skips anything that is already done.

## Experiments

| Command | What it does |
|---|---|
| `MODEL=<id> ./run-all.sh` | Full pipeline for one model: single, double, baselines, mechanistic analysis (`SKIP_TRIPLE=0` adds triples) |
| `./run-single.sh` | Single attributes (9 languages, 14 behaviours): prompting vs. CAA vs. CLAS |
| `./run-double.sh` | Language x behaviour composition: CAA, CLAS, Joint-CLAS, sequential gates |
| `./run-triple.sh` | Language x style x safety composition |
| `MODEL=<id> ./run-orbit.sh` | ORBIT baseline (`BEHAVS="a,b ..."` for triples) |
| `MODEL=<id> ./run-ksteer.sh` | K-Steer baseline (`COMBOS="a,b ..."` for triples) |
| `MODEL=<id> ./run-knowledge.sh` | Knowledge retention (MMLU, ARC, Winogrande) under steering |
| `MODEL=<id> ./mech/run-single.sh` | Mechanistic figures from single-attribute runs only |
| `MODEL=<id> ./mech/run-double.sh` | Mechanistic figures and tables, singles + pairs |
| `MODEL=<id> ./mech/run-triple.sh` | Mechanistic figures and tables, triples |

Useful knobs: `LANGS`, `BEHAVIORS` / `COMBOS`, `EVAL_LIMIT` and `N_TUNE` for quick runs, and `OFFLINE=0` the first time a model or dataset has to be downloaded. To add a new model family, measure its residual norm with `python src/calibrate_alpha.py --model <id>` and add a case to `set_family` in `common.sh`.

## Extra analyses

Set `PYTHONPATH=src` for these.

```bash
python src/cross_lingual_eval.py --model <id> --run_dir runs/<model> --prompt_lang zh pt hi fr cz el no   # unseen input languages
python src/directions_multilang.py --model <id> --run_dir runs/<model> --langs de,ja,ru,ko,es,it,ar,pl,en   # refit language directions
python src/cross_lingual_eval_multilang.py --model <id> --run_dir runs/<model> --prompt_lang zh pt hi fr cz el no
python src/judge_validation.py --model <id> --run_dir runs/<model> --judge Qwen/Qwen3-30B-A3B-Instruct-2507
python src/time_gate_training.py --model <id> --run_dir runs/<model> --lang it --behaviour jailbreak:present
```

## Paper tables and figures

```bash
python src/tables/make_tables.py --model <model-slug>   # per model -> tables/<model>/
python src/tables/make_averages.py                      # averages over models -> tables/averages/
python src/tables/ablations/make_<name>.py              # ablations, significance -> tables/ablations/
```

**Citation:**
- If you use this work in your research, please cite our paper:

```bibtex
@article{gurgurov2026compositional,
  title={Compositional Activation Steering Across Languages and Behaviors with Contextual Gates},
  author={Gurgurov, Daniil and Maurya, Akansh and van Genabith, Josef and Ostermann, Simon and Yanaka, Hitomi},
  journal={arXiv preprint arXiv:2610.24906},
  year={2026}
}
```