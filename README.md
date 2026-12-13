# BUSI AI — Clasificarea ecografiilor mamare cu Deep Learning

[![CI](https://github.com/GeorgianaStan/busi-ultrasound-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/GeorgianaStan/busi-ultrasound-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![uv](https://img.shields.io/badge/deps-uv-de5fe9) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c) ![FastAPI](https://img.shields.io/badge/FastAPI-API-009688) ![Tests](https://img.shields.io/badge/tests-pytest%20%2B%20Playwright-success)

Sistem complet de **Computer Vision** care clasifică ecografiile mamare în **Normal / Benign / Malign**, explică vizual decizia (**Grad-CAM**) și este livrat ca produs software: **pipeline ML reproductibil, API REST, interfață web, bază de date, teste automate și CI/CD**.

> ⚠️ Proiect educațional (proiect final, curs Machine Learning). Nu este un dispozitiv medical.

![Interfața web](docs/ui.png)

---

## 1. Problema și contextul de business

O rețea de clinici de imagistică vrea un instrument de **triaj**: fiecare ecografie mamară nouă este analizată automat, iar cazurile suspecte de malignitate ajung primele la medicul radiolog.

- **Tip problemă:** clasificare de imagini, 3 clase (normal, benign, malign)
- **Utilizare:** „al doilea cititor” și prioritizarea listei de lucru a medicului
- **Impact:** timp mai scurt până la diagnostic pentru cazurile maligne și risc mai mic de a rata un cancer
- **Metrica principală:** **recall pe clasa malign** (un cancer ratat e mai grav decât o alarmă falsă), plus F1 macro, pentru că clasele sunt dezechilibrate

## 2. Dataset

**BUSI — Breast Ultrasound Images Dataset**
- Link: https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset
- Al-Dhabyani W., Gomaa M., Khaled H., Fahmy A. *Dataset of breast ultrasound images*. Data in Brief 28 (2020) 104863
- **780 de imagini PNG** de la 600 de paciente, în 3 foldere: `normal` (133), `benign` (437), `malignant` (210)
- Fiecare imagine cu tumoră are și o **mască** (`*_mask.png`), adică conturul tumorii desenat de medici
- Licență CC0. Descărcarea e automată (`kagglehub`, fără cont)

**Capcana evitată:** măștile stau în același folder cu imaginile. Codul le separă explicit, iar un test de regresie verifică asta. Unele copii ale setului amestecă măștile cu imaginile (~1.578 de fișiere), ceea ce duce la data leakage.

## 3. Rezultate

După `uv run python -m busi.pipeline all`, rezultatele apar în `reports/` (incluse și în acest repository):

| Fișier | Conținut |
|---|---|
| `reports/comparatie_modele.csv` | tabelul comparativ al modelelor (val + test) |
| `reports/metrics.json` | toate metricile, per clasă |
| `reports/figures/*.png` | 17 grafice: EDA, curbe de antrenare, confusion matrix, ROC, Grad-CAM, erori |
| `artifacts/metadata.json` | modelul final și metricile lui pe test |
| `artifacts/models/resnet18.pth` | **modelul final antrenat** (45 MB), inclus, ca aplicația să pornească fără reantrenare |

Modele comparate: **CNN simplu** (de la zero, baseline), **ResNet18** și **EfficientNet-B0** (transfer learning) și un **Ensemble** din cele mai bune două. Modelul final se alege după F1 macro pe **validare**, iar rezultatele se raportează pe **test**.

**Rezultatele obținute** (CPU, 15 epoci pentru CNN, 8 pentru transfer learning; 117 imagini de test):

| Model | F1 macro (validare) | Accuracy (test) | F1 macro (test) | Recall malign | Precision malign | AUC | Parametri |
|---|---|---|---|---|---|---|---|
| **ResNet18** ✅ final | **0,875** | **0,940** | **0,932** | **0,903** | **0,933** | **0,969** | 11,2 M |
| Ensemble (ResNet18 + EfficientNet-B0) | 0,853 | 0,897 | 0,889 | 0,903 | 0,848 | 0,967 | 15,2 M |
| EfficientNet-B0 | 0,842 | 0,821 | 0,822 | 0,871 | 0,692 | 0,957 | 4,0 M |
| CNN simplu (baseline) | 0,506 | 0,598 | 0,598 | 0,839 | 0,578 | 0,801 | 0,4 M |

**Concluzii:**
- **Transfer learning-ul face diferența:** F1 0,60 (CNN de la zero) → 0,93 (ResNet18).
- **Modelul final, ResNet18**, găsește 28 din 31 de cazuri maligne din test (recall 90%), cu ~2 alarme false (precision 93%).
- **Ensemble-ul nu a ajutat:** EfficientNet, mai slab, a „diluat” predicțiile ResNet18. Un ensemble ajută doar când modelele sunt comparabile.
- CNN-ul simplu are recall malign bun (0,84), dar precision mică (0,58), deci multe alarme false. De aceea raportăm ambele metrici și F1.

### Mediul de antrenare și împărțirea datelor

**Calculatorul folosit:**

| Componentă | Valoare | Consecință |
|---|---|---|
| Procesor | Intel Core i7-8565U (4 nuclee, 1,8 GHz) | antrenarea s-a făcut pe **CPU** |
| Memorie | 8 GB RAM | imaginile sunt ținute în memorie (~150 MB), fără probleme |
| Placă video | NVIDIA GeForce MX130 (2 GB) | prea veche pentru versiunile actuale de PyTorch (CUDA), deci nefolosită |
| Sistem | Windows 11, Python 3.14, PyTorch 2.15 (CPU) | |

**Ce a influențat calculatorul: numărul de epoci.** Pe CPU, o epocă durează ~1 min (CNN), ~1,3 min (ResNet18) și ~2,5 min (EfficientNet-B0). Cu valorile implicite (30 de epoci CNN, 15 transfer learning), antrenarea ar fi durat ~2 ore, așa că le-am redus la **15 și 8** (variabilele `BUSI_EPOCHS_CNN`, `BUSI_EPOCHS_TL`). Durata efectivă: CNN ~16 min, ResNet18 ~12 min, EfficientNet-B0 ~22 min. ResNet18 a obținut cel mai bun scor chiar la ultima epocă, deci pe un GPU, cu mai multe epoci, rezultatul s-ar putea îmbunătăți.

**Ce NU depinde de calculator: împărțirea datelor.** Am folosit **70% / 15% / 15%** (stratificat, `seed = 42`):

| Set | Imagini | Benign | Malign | Normal | Rol |
|---|---|---|---|---|---|
| Train | 544 | 305 | 146 | 93 | modelul învață |
| Validare | 117 | 65 | 32 | 20 | alegem epoca și modelul final |
| Test | 117 | 66 | 31 | 20 | evaluarea finală, folosit o singură dată |

De ce 70/15/15: fișa propune 80/20 train/test, dar am avut nevoie și de un set de **validare**, ca să aleg epoca și modelul fără să folosesc testul. Variantele analizate:
- **80/10/10:** testul ar fi avut doar ~21 de imagini maligne, deci o singură greșeală ar fi schimbat recall-ul cu ~5%;
- **60/20/20:** modelul ar fi învățat din ~80 de imagini mai puțin, pe un set deja mic.

70/15/15 e echilibrul dintre destule date de antrenare și o evaluare stabilă. O variantă mai robustă, **cross-validation pe 5 fold-uri**, ar fi cerut de 5 ori mai mult timp de antrenare pe CPU, deci rămâne un pas următor.

## 4. Structura proiectului

```
busi-ultrasound-ai/
├── src/busi/
│   ├── config.py          # configurare centrală (override prin variabile BUSI_*)
│   ├── data.py            # descărcare, indexare, curățare, split, transformări
│   ├── eda.py             # 10 grafice EDA
│   ├── models.py          # CNN simplu, ResNet18, EfficientNet-B0
│   ├── train.py           # antrenare + monitorizare + checkpointing
│   ├── evaluate.py        # metrici + grafice de evaluare
│   ├── gradcam.py         # explicabilitate Grad-CAM
│   ├── predict.py         # inferență (folosită de API)
│   ├── pipeline.py        # CLI: data | eda | train | evaluate | all
│   └── api/               # FastAPI + SQLite + interfața web (static/)
├── notebooks/proiect_ecografii_mamare.ipynb   # notebook-ul cu toate cerințele cursului
├── tests/                 # pytest: date, modele, API, pipeline; e2e/: Playwright
├── scripts/make_synthetic_dataset.py          # date sintetice pentru teste/CI
├── presentation/          # generatorul prezentării PowerPoint
├── .github/workflows/ci.yml                   # CI: lint → teste → e2e → docker
├── Dockerfile, docker-compose.yml, Makefile
└── pyproject.toml, uv.lock          # dependențe gestionate cu uv (versiuni fixate)
```

## 5. Rulare locală

**Cerințe:** [uv](https://docs.astral.sh/uv/) (instalează și Python-ul potrivit), Git și, opțional, Node.js 18+ (pentru prezentare) și Docker.

Dependențele sunt definite în `pyproject.toml`, iar versiunile exacte sunt fixate în `uv.lock`, deci instalarea e reproductibilă pe orice mașină. PyTorch se instalează în varianta CPU.

**Pornire rapidă, fără reantrenare.** Modelul final (`artifacts/models/resnet18.pth`, 45 MB, plus `artifacts/metadata.json`) și rezultatele (`reports/`) sunt incluse în repository:

```bash
git clone https://github.com/GeorgianaStan/busi-ultrasound-ai.git
cd busi-ultrasound-ai
uv sync                                              # creează .venv și instalează tot
uv run python -m uvicorn busi.api.main:app           # http://localhost:8000  (Swagger: /docs)
```

**Toate comenzile:**

```bash
uv run python -m busi.pipeline all                   # date → EDA → antrenare → evaluare (~50 min pe CPU)
uv run python -m pytest                              # teste + coverage
uv run python -m playwright install chromium         # o singură dată, pentru testele UI
uv run python -m pytest -m e2e tests/e2e --base-url http://localhost:8000 -o addopts=""
uv run python -m jupyter notebook notebooks/proiect_ecografii_mamare.ipynb
cd presentation && npm install && node build_presentation.js   # prezentarea PowerPoint
```

Cu `make` (Linux/Mac): `make setup`, `make pipeline`, `make serve`, `make test`, `make slides`.

**Setări:** numărul de epoci e în fișierul **`settings.env`**, citit automat. Valorile folosite pentru rezultatele raportate: 15 epoci CNN, 8 transfer learning. Pentru o rulare diferită, fără să modifici fișierul, setezi variabila în terminal, de exemplu `$env:BUSI_EPOCHS_TL="15"` (PowerShell). Prioritate: cod < `settings.env` < variabilă de mediu.

**Windows:** comenzile folosesc forma `uv run python -m ...`, pentru că pe Windows 11 cu Smart App Control activ executabilele generate (`pytest.exe`, `uvicorn.exe`) pot fi blocate.

## 6. API REST

| Metodă | Endpoint | Descriere |
|---|---|---|
| GET | `/api/health` | starea serviciului și a modelului |
| GET | `/api/model` | modelul final și metricile lui pe test |
| POST | `/api/predict` | imagine → clasă, probabilități, Grad-CAM (base64) |
| GET | `/api/predictions` | istoric (paginare `limit`/`offset`, filtru `label`) |
| GET | `/api/predictions/{id}` | o predicție |
| PATCH | `/api/predictions/{id}/feedback` | diagnosticul medicului (`{"true_label": "benign"}`) |
| DELETE | `/api/predictions/{id}` | ștergere |
| GET | `/api/stats` | monitorizare: distribuție, încredere medie, acord cu medicii |

```bash
curl -F "file=@ecografie.png" http://localhost:8000/api/predict?gradcam=false
```

Validările întorc **400** (imagine coruptă sau goală), **413** (>10 MB), **415** (tip greșit), **422** (parametri invalizi) și **503** (model neantrenat).

**Baza de date:** SQLite prin SQLAlchemy (`data/predictions.db`). Pentru PostgreSQL schimbi doar `BUSI_DB_URL`.

## 7. Calitate și CI/CD

- **Teste unitare:** indexare (măștile excluse), duplicate, split disjunct, stratificat și reproductibil, transformări, ponderi, forma ieșirii modelelor, Grad-CAM, metrici
- **Teste API:** contract, determinism, validări de input (parametrizate), ciclul complet istoric → feedback → statistici → ștergere, 503 fără model
- **Test pipeline end-to-end** pe date sintetice (`@pytest.mark.slow`)
- **Teste E2E Playwright:** încărcare, rezultat, Grad-CAM, istoric, feedback, mesaj de eroare (`data-testid` pe elementele UI)
- **GitHub Actions** la fiecare push: `lint` → `test` (coverage + JUnit) → `e2e` (screenshot la eșec) → `docker build`

Testele **nu** au nevoie de setul real: `scripts/make_synthetic_dataset.py` generează imagini artificiale cu aceeași structură.

## 8. Docker

```bash
docker compose up --build
```

## 9. Cerințele fișei de proiect

| Criteriu | Unde |
|---|---|
| Funcționalitate | `uv run python -m busi.pipeline all`, aplicația web, testele trec în CI |
| EDA (10 grafice + observații) | notebook §3, `reports/figures/01–10` |
| Preprocesare | notebook §4, `src/busi/data.py` |
| Modele (3 + ensemble, justificate) | notebook §5, `src/busi/models.py` |
| Antrenare + monitorizare | notebook §6, `11_curbe_antrenare.png` |
| Evaluare (CM, accuracy, P/R/F1, ROC) | notebook §7 |
| Comparație + model final | notebook §8, `comparatie_modele.csv` |
| Cod comentat, organizat | `src/busi/`, ruff în CI |
| README | acest fișier |
| **Avansat** | augmentare, train/val/test, mai multe modele, analiza erorilor, model salvat, notebook organizat, **ensemble**, **API**, **interfață**, **dashboard de monitorizare**, Grad-CAM, bază de date, teste, CI/CD, Docker |

## 10. Limitări

Setul de date e mic și provine dintr-un singur spital și de pe un singur tip de aparat. Nu există ID-ul pacientei, deci imagini ale aceleiași paciente pot ajunge în seturi diferite. Unele imagini conțin marcaje (text, rigle). Rezultatele nu sunt validate clinic.

## Autor

**Ioana-Georgiana Stan**: proiect final, curs Machine Learning (2026).

## Licență

Cod: MIT. Date: BUSI (CC0), citați articolul original.
