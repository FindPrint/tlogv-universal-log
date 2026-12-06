# TLogV (`v1.2.0`) & `UNIVERSAL_LOG v8.12.0` — Benchmark Scientifique Multi-Domaines, Moteur Modulaire + Monolithe Synchronisé & Banc Longitudinal Réel

[![CI](https://img.shields.io/badge/CI-Ubuntu%20%26%20Windows-2ea44f)](#reproduction-multi-plateformes)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)](#reproduction-multi-plateformes)

Étude scientifique reproductible, auditée et bilingue (**FR / EN**) de **rotation exhaustive Contrôle × Cible**, d'intégration de **flux peu communs** et d'**ablation bidirectionnelle (*Enlever / Ajouter*)** couvrant **17 systèmes réels et exacts** :

1. **Volet Confirmatoire Physique & Contrôles $H_0$ (`TLogV v1.1.0`, socle figé `UNIVERSAL_LOG v8.11.3`)** :
   - **Ising 2D classique** ($L \in \{16, 32, 64\}$, Swendsen-Wang exact, $T_c^{\text{Onsager}} = 2.2692$),
   - **Ising 1D quantique TFIM** ($N \in \{8, 10, 12, 14\}$, diagonalisation exacte Lanczos, $g_c^{\text{Pfeuty}} = 1.0000$),
   - **2 contrôles négatifs $H_0$** gaussiens i.i.d. (`n=80` sur 4 graines poolées et `n=500` apparié aux cohortes cliniques).
2. **Volet Exploratoire Oncologie Transversale (`TLogV v1.1.0`, zéro imputation, strictement associatif)** :
   - **4 cohortes réelles multi-échelles** : UCI WDBC ($n=569$), TCGA-COADREAD ($n=343$), TCGA-LUAD ($n=467$), TCGA-BRCA ($n=976$).
3. **Architecture Modulaire `UNIVERSAL_LOG v8.12.0` + Monolithe Racine Synchronisé & Banc Longitudinal Réel (`TLogV v1.2.0`)** :
   - **Découpage modulaire en DAG strict (21 modules)** sous [`src/universal_log/`](src/universal_log/) intégrant les **6 correctifs prouvés par l'audit** (`118/118` auto-tests `--self-test` passés),
   - **Monolithe autonome toujours synchronisé à la racine** : [`Universal-Log-V8-12-0-Agents-Monolith-tension-grammar.py`](Universal-Log-V8-12-0-Agents-Monolith-tension-grammar.py), compilé de manière déterministe par [`scripts/build_monolith.py`](scripts/build_monolith.py) et vérifié octet-pour-octet par la CI (`--check`), tandis que le monolithe amont historique `v8.11.3` reste intact et scellé par SHA-256 pour la reproductibilité exacte de l'audit `v1.1.0`,
   - **4 séries temporelles longitudinales multivariées réelles & contrôle AR(1)** évaluées avec **$M=199$ substituts IAAFT + FDR Benjamini-Hochberg inter-couples** :
     - **Système Terre** (`longitudinal_climate_earth_system`, NOAA GML $\text{CO}_2$/$\text{CH}_4$ + NASA GISTEMP + SILSO + NOAA ONI, 1984–2026, $n=168$ trimestres complets),
     - **Neurophysiologie EEG 14 canaux** (`longitudinal_eeg_neurophysiology`, UCI #264, $n=180$ fenêtres chronologiques, état oculaire strictement masqué),
     - **Surveillance Clinique-Épidémiologique USA** (`longitudinal_epi_icu_usa`, OWID/CDC/HHS, juil. 2020–avr. 2023, $n=143$ semaines complètes),
     - **Contrôle Négatif Longitudinal Autocorrélé $H_0$** (`longitudinal_null_ar1_n150`, AR(1) multivarié stationnaire $\phi=0,78, \rho=0,45$, $n=150$).

---

## Documentation Scientifique & Rapports d'Audit (FR & EN)

| Document | Langue | Contenu |
| :--- | :---: | :--- |
| [`docs/LIVRE_BLANC_TLOGV.md`](docs/LIVRE_BLANC_TLOGV.md) | FR | Livre blanc complet : physique exacte, théorèmes 1 & 2, oncologie exploratoire, refactorisation `v8.12.0`, banc longitudinal réel $M=199$ |
| [`docs/WHITE_PAPER_TLOGV_EN.md`](docs/WHITE_PAPER_TLOGV_EN.md) | EN | Full English Scientific White Paper (confirmatory physics, exploratory oncology, `v8.12.0` upgrades, real longitudinal $M=199$ benchmark) |
| [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md) | FR | Rapport d'audit indépendant : constats critiques C1–C5, vérification des 6 correctifs `v8.12.0`, sensibilité de bord `Katz` sur AR(1) |
| [`docs/AUDIT_REPORT_EN.md`](docs/AUDIT_REPORT_EN.md) | EN | Independent Technical Audit Report (English) |
| [`results/reproducibility_manifest.json`](results/reproducibility_manifest.json) | JSON | Empreintes SHA-256 de tous les codes, données traitées, tables maîtresses, audits et monolithes |
| [`CITATION.cff`](CITATION.cff) · [`LICENSE`](LICENSE) | Meta | Citation académique CFF 1.2.0 et licence MIT |

---

## Architecture du Dépôt

```text
TLogV/
├── Universal-Log-V8-12-0-Agents-Monolith-tension-grammar.py   # Monolithe v8.12.0 synchronisé à la racine (compilé)
├── Universal-Log-V8-11-3-Agents-Monolith-tension-grammar.py   # Socle historique immuable v8.11.3 (audit v1.1.0)
├── Universal-Log-V8-11-3-Agents-Monolith-tension-grammar-1.py # Variante historique TG-4 (comparaison orthogonale)
├── contextual_tension_grammar.py                              # Script autonome historique TG-4
├── src/
│   ├── universal_log/          # Package modulaire canonique v8.12.0 (21 modules DAG + __main__.py)
│   └── tlogv_study/            # Pipeline d'étude, bancs Ising/TFIM/Cancer/Longitudinal, audit & figures
├── scripts/
│   ├── build_monolith.py       # Compilateur déterministe src/universal_log/ -> monolithe racine (--check en CI)
│   ├── 01_build_datasets.py .. 05_run_v11_hardening.py  # Reproduction complète v1.1.0
│   ├── 06_run_longitudinal_v812.py                      # Validation comparative v8.12.0 + banc longitudinal M=199
│   ├── 07_generate_longitudinal_figure.py               # Figure 9 (300 DPI)
│   └── run_all.py              # Orchestration complète hors-ligne
├── data/
│   ├── raw/                    # Snapshots hors-ligne (TCGA JSON, WDBC, NOAA/NASA/SILSO/UCI/OWID longitudinal)
│   └── processed/              # 17 systèmes canoniques traités (13 v1.1.0 + 4 longitudinaux v1.2.0) + manifestes
├── results/
│   ├── tables/                 # Tables maîtresses CSV/Parquet (v1.1.0 + longitudinal v8.12.0)
│   ├── audit/                  # Synthèses JSON (audit v1.1.0, hardening, validation comparative v8.12.0, longitudinal)
│   └── figures/                # 9 figures haute résolution (300 DPI, fig01 .. fig09)
├── docs/                       # Livres blancs & rapports d'audit bilingues FR / EN
└── tests/                      # Suite pytest (intégrité physique, combinatoire, SHA-256, parité v8.12.0)
```

---

## Principes Épistémologiques & Non-Revendications (Principe P8)

- **Séparation stricte Confirmatoire / Exploratoire** : les lois exactes d'Ising/TFIM, les contrôles négatifs $H_0$, le Théorème 1 (résolution BH-FDR), le Théorème 2 (repliement de branche) et les 6 correctifs `v8.12.0` constituent le volet confirmatoire ; les cohortes oncologiques transversales (TCGA/WDBC) et les correspondances calendaires longitudinales sont strictement **observationnelles, associatives et génératrices d'hypothèses**. Note : le seuil confirmatoire intra-couple $\alpha = 0,03$ est le seuil natif historique d'`UNIVERSAL_LOG` (`v8.9.5+`), calibré pour que le nombre minimal admissible de substituts rapides $M=33$ satisfasse $(M+1)\alpha = 34 \times 0,03 = 1,02 \ge 1$ ($p_{\min} = 1/34 \le 0,03$), conservé identique à $M=99$ et $M=199$ pour garantir la comparabilité inter-versions.
- **Aucune inférence causale ni diagnostique** : `UNIVERSAL_LOG` détecte et falsifie des ruptures statistiques et des structures non-linéaires conditionnelles ; aucun verdict (même Grade A ou $q_{\text{BH}} \le 0,05$) ne constitue une preuve causale, un mécanisme biologique démontré ou un outil diagnostique clinique.
- **Transparence complète des résultats négatifs et limites** : les absences de signal (`TCGA-LUAD`, `null_gaussian`, `longitudinal_null_ar1_n150` en Couches A/B/FDR), la fragilité aux ex-aequo (9/13 paires quantifiées en oncologie), et la sensibilité de bord de l'agent `Katz` sous IAAFT circulaire sur séries fortement autocorrélées ($\phi = 0,78$) sont intégralement rapportés et quantifiés.

---

## Reproduction Multi-Plateformes

```bash
# Linux / macOS
pip install -r requirements.txt flake8
pip install --no-deps -e .                        # Installe universal_log et tlogv_study en mode édition
python scripts/build_monolith.py --check          # Vérification de parité octet-pour-octet du monolithe racine
flake8 src/ scripts/ tests/                       # 0 erreur de lint
pytest -v tests/                                  # 18/18 tests d'intégrité, physique, SHA-256 & parité v8.12.0
python -m universal_log --self-test               # 118/118 auto-tests du package modulaire v8.12.0
python Universal-Log-V8-12-0-Agents-Monolith-tension-grammar.py --self-test  # 118/118 sur le monolithe racine
python scripts/06_run_longitudinal_v812.py        # Validation comparative v8.12.0 + banc longitudinal M=199
```

```powershell
# Windows (PowerShell)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt flake8
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe scripts\build_monolith.py --check
.\.venv\Scripts\flake8.exe src/ scripts/ tests/
.\.venv\Scripts\pytest.exe -v tests/
.\.venv\Scripts\python.exe -m universal_log --self-test
.\.venv\Scripts\python.exe Universal-Log-V8-12-0-Agents-Monolith-tension-grammar.py --self-test
```
