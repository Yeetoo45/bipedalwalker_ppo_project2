# PPO BipedalWalker-v3 — projekt zaliczeniowy RL

Temat: **Uczenie przez wzmacnianie autonomicznego robota kroczącego poruszającego się w trudnym terenie z wykorzystaniem algorytmu PPO**.

Projekt trenuje agenta PPO w środowisku `BipedalWalker-v3` z biblioteki Gymnasium, porównuje 3 zestawy hiperparametrów oraz 2 architektury sieci neuronowych. Dla każdej konfiguracji uruchamianych jest 10 treningów z różnymi seedami po minimum 50 000 kroków.

## Struktura

```text
bipedalwalker_ppo_project/
├── src/
│   ├── config.py
│   ├── env_utils.py
│   ├── callbacks.py
│   ├── train.py
│   ├── evaluate.py
│   ├── plot_results.py
│   ├── benchmark.py
│   ├── make_architecture_diagrams.py
│   └── run_full_experiment.py
├── models/
├── plots/
├── logs/
├── results/
├── videos/
├── requirements.txt
├── report.md
└── README.md
```

## Instalacja

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

Jeżeli instalacja `gymnasium[box2d]` wywali się na Linuxie, doinstaluj `swig`:

```bash
sudo apt install swig
pip install -r requirements.txt
```

## Szybki test instalacji

```bash
python -m src.run_full_experiment --smoke-test
```

Tryb testowy robi bardzo krótki trening tylko po to, żeby sprawdzić, czy środowisko, logi, wykresy i zapis modeli działają.

## Pełny eksperyment zgodny z wymaganiami

```bash
python -m src.run_full_experiment
```

Pełny eksperyment wykonuje:

- 3 zestawy hiperparametrów,
- 2 architektury sieci,
- 10 seedów na konfigurację,
- minimum 50 000 kroków na trening,
- zapis modeli,
- zapis CSV,
- wykresy średniej nagrody i odchylenia standardowego,
- wybór najlepszego agenta,
- deterministyczną ewaluację najlepszego modelu,
- zapis filmu działania agenta.

## Uruchamianie pojedynczych modułów

Trening:

```bash
python -m src.train
```

Wykresy:

```bash
python -m src.plot_results
```

Ewaluacja najlepszego modelu:

```bash
python -m src.evaluate --record-video
```

Benchmark czasów:

```bash
python -m src.benchmark
```

Schematy architektur:

```bash
python -m src.make_architecture_diagrams
```

## Wyniki

Po uruchomieniu eksperymentu najważniejsze pliki pojawią się tutaj:

- `results/training_eval_results.csv` — wyniki ewaluacji w trakcie treningu,
- `results/final_model_scores.csv` — końcowe wyniki modeli,
- `results/best_model_summary.csv` — najlepszy model,
- `results/deterministic_evaluation.csv` — wynik deterministycznego agenta,
- `results/benchmark_timings.csv` — czas kroku środowiska i epizodu,
- `plots/learning_curves_by_hparams.png`,
- `plots/learning_curves_by_architecture.png`,
- `plots/final_scores_comparison.png`,
- `plots/architecture_A.png`,
- `plots/architecture_B.png`,
- `videos/` — nagranie najlepszego agenta.
