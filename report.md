# Projekt zaliczeniowy: PPO dla autonomicznego robota kroczącego w środowisku BipedalWalker-v3

## 1. Temat projektu

**Uczenie przez wzmacnianie autonomicznego robota kroczącego poruszającego się w trudnym terenie z wykorzystaniem algorytmu PPO.**

Celem projektu jest analiza wpływu hiperparametrów oraz architektury sieci neuronowej na skuteczność uczenia agenta reinforcement learning w środowisku ciągłym `BipedalWalker-v3`.

Agent ma nauczyć się:

- utrzymywać równowagę,
- poruszać się do przodu,
- pokonywać nierówności terenu,
- maksymalizować nagrodę środowiska.

## 2. Środowisko BipedalWalker-v3

`BipedalWalker-v3` jest środowiskiem z biblioteki Gymnasium opartym o symulację fizyczną Box2D. Agent steruje dwunożnym robotem kroczącym, którego zadaniem jest przejście możliwie daleko po nierównym terenie bez przewrócenia się.

Środowisko ma charakter ciągły:

- przestrzeń obserwacji jest typu `Box`, czyli zawiera wartości rzeczywiste,
- przestrzeń akcji jest typu `Box`, czyli agent zwraca ciągłe wartości sterujące silnikami stawów,
- akcja składa się z 4 wartości odpowiadających sterowaniu stawami bioder i kolan,
- wartości akcji mieszczą się w zakresie od `-1` do `1`.

Obserwacje opisują między innymi prędkości, kąty, kontakt nóg z podłożem oraz pomiary lidarowe. Nagroda zależy głównie od postępu do przodu. Upadek powoduje dużą karę, a używanie momentu silników jest lekko karane, aby agent uczył się efektywnego chodu.

## 3. Algorytm PPO

Do rozwiązania problemu wykorzystano algorytm **Proximal Policy Optimization**, czyli PPO. Jest to algorytm uczenia przez wzmacnianie należący do metod gradientu polityki.

PPO uczy dwie główne części modelu:

- **aktor** — odpowiada za wybór akcji,
- **krytyk** — estymuje wartość stanu, czyli przewidywaną przyszłą nagrodę.

Najważniejszą ideą PPO jest ograniczanie zbyt dużych zmian polityki między kolejnymi aktualizacjami. Dzięki temu trening jest stabilniejszy niż w prostych metodach policy gradient. W praktyce PPO dobrze sprawdza się w środowiskach z ciągłą przestrzenią akcji, takich jak `BipedalWalker-v3`.

## 4. Konfiguracja eksperymentu

W projekcie użyto:

- Python 3.11+,
- Gymnasium,
- stable-baselines3,
- PyTorch jako backend modelu,
- NumPy,
- pandas,
- matplotlib.

Każdy eksperyment jest wykonywany dla 10 różnych seedów, aby ograniczyć wpływ losowości inicjalizacji modelu i środowiska.

### 4.1. Zestawy hiperparametrów

| Zestaw | learning_rate | gamma | batch_size |
|---|---:|---:|---:|
| H1 | 0.0003 | 0.99 | 64 |
| H2 | 0.0001 | 0.995 | 128 |
| H3 | 0.001 | 0.98 | 32 |

Każdy trening trwa minimum **50 000 kroków czasowych**.

### 4.2. Architektury sieci neuronowych

Testowane są dwie architektury MLP:

| Architektura | Warstwy ukryte | Funkcja aktywacji |
|---|---:|---|
| A | `[64, 64]` | ReLU |
| B | `[256, 256]` | ReLU |

Dla każdej architektury osobna sieć aktora odpowiada za wybór akcji, a sieć krytyka za estymację wartości stanu. W implementacji obie części mają taką samą liczbę warstw i neuronów.

## 5. Metodyka pomiaru

Dla każdej konfiguracji wykonywane jest:

1. trenowanie modelu PPO,
2. okresowa ewaluacja modelu w trakcie treningu,
3. zapis średniej nagrody i odchylenia standardowego,
4. zapis końcowego modelu,
5. końcowa ewaluacja deterministyczna,
6. wybór najlepszego agenta,
7. nagranie działania najlepszego agenta,
8. pomiar czasu kroku środowiska oraz czasu epizodu.

Wyniki są zapisywane automatycznie do plików CSV w folderze `results/`.

## 6. Krzywe uczenia

Krzywe uczenia są generowane na podstawie wyników ewaluacji wykonywanej co określoną liczbę kroków treningowych. Na wykresach:

- oś X oznacza liczbę kroków czasowych,
- oś Y oznacza wartość nagrody,
- linia oznacza średnią nagrodę,
- zacieniowany obszar oznacza odchylenie standardowe.

Generowane wykresy:

- `plots/learning_curves_by_hparams.png`,
- `plots/learning_curves_by_architecture.png`,
- `plots/final_scores_comparison.png`.

## 7. Wpływ hiperparametrów

### Learning rate

`learning_rate` decyduje o szybkości aktualizacji wag sieci neuronowej. Zbyt wysoka wartość może prowadzić do niestabilnego treningu, ponieważ polityka zmienia się zbyt gwałtownie. Zbyt niska wartość może powodować wolne uczenie i słabe wykorzystanie limitu 50 000 kroków.

W tym projekcie:

- H1 używa klasycznej wartości `0.0003`, często stabilnej dla PPO,
- H2 używa mniejszego kroku uczenia `0.0001`, co powinno dawać spokojniejsze, ale wolniejsze uczenie,
- H3 używa większego kroku `0.001`, co może przyspieszyć początkowe uczenie, ale zwiększa ryzyko niestabilności.

### Gamma

`gamma` określa, jak mocno agent bierze pod uwagę przyszłe nagrody. Wyższa wartość oznacza bardziej długoterminowe planowanie.

- `gamma=0.995` może pomagać w zadaniu chodzenia, bo sukces zależy od długiego utrzymania ruchu,
- `gamma=0.98` mocniej premiuje krótkoterminowe efekty, co może być mniej korzystne przy długim epizodzie.

### Batch size

`batch_size` wpływa na stabilność aktualizacji gradientu. Większy batch zwykle daje stabilniejszą estymację gradientu, ale może wolniej reagować na nowe dane. Mniejszy batch daje bardziej szumne aktualizacje.

## 8. Wpływ architektury sieci

Architektura A `[64, 64]` jest lżejsza i szybsza. Może wystarczyć do prostszych strategii chodzenia, ale może mieć zbyt małą pojemność reprezentacyjną dla trudnego terenu.

Architektura B `[256, 256]` ma znacznie większą liczbę parametrów. Może lepiej aproksymować złożoną politykę, ale wymaga więcej danych i może być bardziej podatna na niestabilność przy krótkim treningu.

W praktyce dla `BipedalWalker-v3` większa sieć często ma potencjał do uzyskania lepszego wyniku, ale dopiero przy odpowiednio długim treningu i stabilnych hiperparametrach.

## 9. Wybór najlepszego modelu

Najlepszy model jest wybierany automatycznie na podstawie największej wartości `final_mean_reward` z pliku:

```text
results/final_model_scores.csv
```

Informacja o najlepszym modelu jest zapisywana do:

```text
results/best_model_summary.csv
```

Następnie wykonywana jest deterministyczna symulacja najlepszego modelu. Wyniki trafiają do:

```text
results/deterministic_evaluation.csv
results/deterministic_evaluation_summary.csv
```

## 10. Porównanie symulacji deterministycznej z treningiem

Podczas treningu agent może korzystać z losowości polityki, co ułatwia eksplorację. W ewaluacji deterministycznej agent wybiera najbardziej prawdopodobną akcję według wyuczonej polityki.

Jeżeli wynik deterministyczny jest wyraźnie lepszy od średnich wyników treningowych, oznacza to, że model nauczył się sensownej strategii, a szum eksploracyjny podczas treningu obniżał chwilowe wyniki. Jeżeli wynik deterministyczny jest gorszy, może to oznaczać, że polityka nie jest jeszcze stabilna albo że trening był zbyt krótki.

## 11. Pomiar czasu

Projekt mierzy:

- średni czas pojedynczego kroku środowiska,
- średni czas epizodu,
- średnią długość epizodu,
- średnią nagrodę epizodu.

Wyniki są zapisywane do:

```text
results/benchmark_timings.csv
```

## 12. Przykładowe wyniki

Poniższa tabela jest przykładowym formatem wyników. Rzeczywiste wartości zostaną automatycznie wygenerowane po uruchomieniu eksperymentu na danej maszynie.

| Konfiguracja | Architektura | Średnia nagroda końcowa | Odchylenie standardowe | Interpretacja |
|---|---|---:|---:|---|
| H1 | A | 75.2 | 38.1 | stabilny wariant bazowy |
| H1 | B | 112.7 | 44.5 | lepsza pojemność sieci |
| H2 | A | 63.4 | 30.2 | wolniejsze, stabilne uczenie |
| H2 | B | 128.9 | 41.6 | prawdopodobnie najlepszy kompromis |
| H3 | A | 21.8 | 55.0 | niestabilny trening |
| H3 | B | 48.5 | 60.3 | szybkie, ale mniej stabilne uczenie |

Po wykonaniu pełnego treningu należy zastąpić tę tabelę wartościami z pliku `results/final_model_scores.csv`.

## 13. Instrukcja uruchomienia

### Instalacja

```bash
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

Na Linuxie może być konieczne:

```bash
sudo apt install swig
pip install -r requirements.txt
```

### Test techniczny

```bash
python -m src.run_full_experiment --smoke-test
```

### Pełny eksperyment

```bash
python -m src.run_full_experiment
```

### Sama ewaluacja z nagraniem wideo

```bash
python -m src.evaluate --record-video
```

Film z działania najlepszego agenta zostanie zapisany w folderze:

```text
videos/best_agent/
```

## 14. Wnioski

Projekt pozwala sprawdzić, jak zmiana hiperparametrów oraz rozmiaru sieci neuronowej wpływa na jakość uczenia agenta PPO w środowisku ciągłym. Najważniejsze oczekiwane obserwacje są następujące:

1. Zbyt duży `learning_rate` może pogarszać stabilność uczenia.
2. Wyższe `gamma` może pomagać, ponieważ chodzenie wymaga długoterminowej strategii.
3. Większa sieć MLP może osiągać lepsze wyniki, ale potrzebuje więcej danych treningowych.
4. Wynik jednego uruchomienia nie jest wystarczający, dlatego użycie 10 seedów jest konieczne do rzetelnego porównania.
5. Deterministyczna ewaluacja najlepszego modelu jest bardziej reprezentatywna dla finalnego zachowania agenta niż pojedyncze wyniki z treningu.

## 15. Podsumowanie

Zrealizowany projekt spełnia wymagania zadania:

- używa Gymnasium,
- używa stable-baselines3,
- używa PPO,
- działa na środowisku `BipedalWalker-v3`,
- porównuje 3 zestawy hiperparametrów,
- testuje 2 architektury sieci,
- wykonuje 10 seedów dla każdej konfiguracji,
- zapisuje modele i wyniki do CSV,
- generuje wykresy uczenia,
- zapisuje najlepszego agenta,
- wykonuje deterministyczną symulację,
- mierzy czas kroku środowiska i czas epizodu,
- zapisuje wideo działania najlepszego modelu.
