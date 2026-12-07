# Rapport d'Audit Scientifique et Méthodologique Indépendant — `TLogV v1.1.0`

**Date** : 2026-12-06 UTC · **Version anglaise** : [AUDIT_REPORT_EN.md](AUDIT_REPORT_EN.md) · **Portée** : Audit de code amont (`UNIVERSAL_LOG v8.11.3`), audit physique (13 systèmes), audit statistique (`p_maxT_global` FWER + BH-FDR, calibration $H_0$ `n=80` poolée 4 graines & `n=500`, $M=33$ vs $M=99$, consensus intra-ex-æquo $B=20$, contrôle anti-biais WDBC, repliement de branche), conformité P1–P8 et chaîne SHA-256.

---

## 1. Tableau de Bord de l'Audit (`v1.1.0` Scorecard)

| Contrôle d'Audit | Statut | Preuve chiffrée |
| :--- | :---: | :--- |
| Intégrité des 3 fichiers amont originaux (non modifiés) | **PASS** | SHA-256 vérifiés (`reproducibility_manifest.json`) |
| Validation physique Ising 2D Classique ($L=64$) | **PASS** | $T_{\chi_{\max}} = T_{C_v,\max} = 2.2747$ vs Onsager $2.2692$ (err $= 0.0055$) |
| Cohérence interne TFIM 1D ($N=8,10,12,14$) | **PASS** | Erreur CFT $c=1/2 = 3.93\times 10^{-6}$ ($N=14$), pente log-log **$-4.00$** ; HF $\le 4.59\times 10^{-4}$ |
| Zéro imputation sur cohortes réelles (WDBC + 3 TCGA) | **PASS** | 0 NaN/Inf ; cas incomplets journalisés dans `data_manifest.json` |
| Conformité Principe P3 (invariance au renommage) | **PASS** | **728 / 728 (100,0 %)** sur Couche A |
| Calibration $H_0$ Couches A & B (`n=80` & `n=500`) | **PASS** | **0 / 112 Grade A/B (0,0 %)** · **0 / 174 ruptures multivariées (0,0 %)** |
| Contrôle FWER `p_maxT_global` Couche C (`n=80` 4 graines & `n=500`) | **PASS** | `FULL` $H_0$ = **0,45 %** (`n=80` poolé) / **3,57 %** (`n=500`) ; *Enlever* = **2,01 % ± 0,38 %** (`n=80`) / **3,57 % ± 1,01 %** (`n=500`) |
| Exactitude `cKDTree` TG-4 vs `pdist` amont | **PASS** | Erreur absolue maximale = **`0.0`** |
| Déterminisme strict inter-exécutions | **PASS** | `tg29_determinism_exact_pass = True` (`zlib.crc32`) |
| Stabilité résolution IAAFT ($M=33$ vs $M=99$) | **PASS** | **34 / 35 accords exacts (97,1 %, $\kappa = 0.951$)** |
| Filtre de consensus intra-ex-æquo ($B=20$, axes `< 60 %` uniques) | **FILTRE APPLIQUÉ** | **3 / 13 couples** robustes non-nuls ($\ge 80\%$) + 1 couple robuste `p_maxT` (95 %) ; 9 couples fragiles explicitement écartés |
| Contrôle anti-biais de sélection WDBC (3 choisis vs 3 aléatoires) | **NUANCÉ / HONNÊTE** | Avantage directionnel TG-29 (**23,8 % vs 16,1 %**, $p=0.061$) et `FULL p_maxT` (19,6 % vs 15,5 %), mais parité `p_maxT` *Enlever* (**18,3 % vs 17,7 %**, $p=0.89$) |
| Portabilité logicielle, lint & tests automatisés | **PASS** | `pyproject.toml` + `requirements.txt` (7 dépendances directes, 0 import non déclaré) + `requirements.lock.txt` + `.flake8` (0 erreur) + `.gitignore` + CI Linux/Windows + **9 / 9 `pytest` réussis** |

> **Contraintes d'architecture documentées** : (i) `monolith_bridge.py` charge exclusivement le monolithe `v8.11.3` par chemin (le paquet pré-installé `universal-log-ts==8.0.0` dans `.venv` n'est jamais importé — aucune double source de vérité) et vérifie le contrat de symboles `REQUIRED_MONOLITH_SYMBOLS` (couplage volontaire figé à la version auditée `v8.11.3`, incluant `_tg_*`). (ii) Sur `ising_classical_L64` (axe `temperature`), l'absence de Grade A/B et `mv_full_T0 = 1.672` (`rejected_autocorrelated_null`, $p_{\text{surr}} = 0.79$) sont explicitement assumés comme limites conservatrices de la détection de saut monotone / variance pré-critique sur pics critiques aigus (cf. Section 4.2 du Livre Blanc).

---

## 2. Constats sur le Code Amont (`UNIVERSAL_LOG v8.11.3`)

1. **C1 [CRITIQUE] — Bug d'ordre statique dans `run_contextual_tension_grammar` (lignes 9301–9308)** : `pair_rotations` recopiait `full_verdicts[target_name]` sans re-trier par `control_name` ni inclure l'axe initial dans les cibles. Impact mesuré : **83,3 %** des verdicts rotatifs modifiés sur Ising $L=64$, **69,0 %** sur $L=32$, **16,7 %–21,4 %** sur les cancers. Corrigé dans `src/tlogv_study/rotation_ablation.py`.
2. **C2 [MAJEUR] — Graine non déterministe `hash()` (lignes 9243, 9270)** : Dépendance à `PYTHONHASHSEED`. Remplacé par `zlib.crc32` déterministe.
3. **C3 [MAJEUR] — Orthogonalité entre monolithe canonique (TG-29) et variante `-1.py` (TG-4)** : Sur 6 526 états, $\kappa = -0.008$ (Ising C), $+0.006$ (Ising Q), $+0.186$ (cancers), $-0.010$ ($H_0$). Les deux moteurs testent des hypothèses nulles distinctes (IAAFT vs permutations de blocs $b=3$) et ne doivent jamais être substitués l'un à l'autre.
4. **C4 [PERFORMANCE] — Complexité $O(n^2)$ dans `_tg_levina_bickel_dim` (ligne 9100)** : Accélération `cKDTree` exacte (`max_abs_err = 0.0`, gain $\approx 40\times$ à $n=976$).

---

## 3. Audits Statistiques Approfondis (`v1.1.0`)

### 3.1 Contrôle de multiplicité à deux niveaux (`p_maxT_global` intra-couple + BH-FDR inter-couples)
- **Niveau 1 (intra-couple, 29 agents)** : `p_maxT_global <= 0.03` ramène le taux de faux positifs $H_0$ en `FULL` à **0,00 %** (`n=80` graine 1) et **0,45 %** (4 graines poolées, 1/224), et en ablation *Enlever* à **2,01 % ± 0,38 %** (`n=80` poolé, 1 344 transitions) et **3,57 % ± 1,01 %** (`n=500`, 336 transitions).
- **Niveau 2 (inter-couples, 56 paires `FULL` & 336 transitions *Enlever*)** :
  - En ablation *Enlever* (`p_maxT`), **10 systèmes structurés sur 11** passent BH-FDR à $q_{\text{BH}} \le 0.0015$ contre `n=500` (et $q_{\text{BH}} \le 2.3\times 10^{-6}$ contre `n=80`), seul `TCGA-LUAD` restant nul ($q = 0.872$).
  - Sur les 56 couples `FULL` pris individuellement à $M=33$ ($p_{\min} = 1/34$), BH-FDR $q \le 0.05$ est satisfait pour 38/56 couples sur Ising $L=64$ et 42–52/56 sur TFIM, mais est mathématiquement plafonné à $q_{\min} = \frac{56}{34 k}$ sur cohortes cancéreuses parcimonieuses ($0.150$ WDBC, $0.299$ BRCA, $0.329$ COADREAD). Un criblage confirmatoire couple-par-couple sur cancers requiert donc $M \ge 199$.

### 3.2 Consensus Intra-Ex-Æquo ($B = 20$) sur tous les couples cancéreux quantifiés (`unique_ratio < 60%`)
Sur les 13 couples cancéreux non-nuls à axe quantifié, **4 couples** seulement résistent à 20 permutations aléatoires des blocs d'ex-æquo au seuil $\ge 80\%$ (3 sur le critère non-nul TG-29, 2 sur `p_maxT <= 0.03`) :
1. `TCGA-COADREAD: aneuploidy_score -> msi_mantis_score` (`uniq=9.3%`) : **100 % non-nul**, **90 % `p_maxT`**
2. `TCGA-COADREAD: tmb_nonsynonymous -> msi_mantis_score` (`uniq=53.1%`) : 55 % non-nul, **95 % `p_maxT`**
3. `TCGA-COADREAD: tbl_score -> msi_mantis_score` (`uniq=39.1%`) : **90 % non-nul**, 15 % `p_maxT`
4. `TCGA-BRCA: buffa_hypoxia_score -> tbl_score` (`uniq=5.0%`) : **85 % non-nul**, 15 % `p_maxT`

Les 9 autres couples (5 %–65 % de consensus) sont classés comme **sensibles à l'ordre arbitraire des ex-æquo** et ne doivent pas fonder d'interprétation isolée.

### 3.3 Contrôle Anti-Biais de Sélection WDBC (3 flux choisis vs 3 tirages aléatoires de colonnes réelles)
- **Choisis (`FD*`, `IsoQ*`, `Pleo*`)** : *Enlever* TG-29 = **23,8 %**, *Enlever* `p_maxT` = **18,3 %**, `STD->FULL p_maxT` = **25,0 %**, $\Delta R^2_{\text{méd}} = +0.1037$, `FULL p_maxT` = **19,6 %**.
- **Pool des 3 tirages aléatoires WDBC** : *Enlever* TG-29 = **16,1 %** ($p_{\text{Fisher}} = 0.061$), *Enlever* `p_maxT` = **17,7 %** ($p = 0.894$), `STD->FULL p_maxT` = **16,7 %**, $\Delta R^2_{\text{méd}} = +0.0720$, `FULL p_maxT` = **15,5 %**.
- **Verdict d'audit** : Pas de *cherry-picking* artificiel face à $H_0$ (`3,57 %`), avantage directionnel modéré des invariants biophysiques sous TG-29, et parité sous `p_maxT` *Enlever*.

### 3.4 Recommandations pour `UNIVERSAL_LOG v8.12`
1. Corriger le re-tri par `control_name` et remplacer `hash()` par `zlib.crc32` dans `run_contextual_tension_grammar`.
2. Exposer un drapeau `control_unimodal_folding_risk` avertissant d'un repliement de branche (Théorème 2).
3. Activer automatiquement un mode consensus intra-ex-æquo ($B \ge 20$) lorsque `control_unique_ratio < 0.60`.
4. Promouvoir `p_maxT_global` (avec option `n_surrogates >= 199` pour BH-FDR inter-couples) comme sortie confirmatoire par défaut de la grammaire contextuelle.

---

## Vérification de Résolution `UNIVERSAL_LOG v8.12.0` & Audit Longitudinal Réel (`TLogV v1.2.0`)

Les 4 recommandations ci-dessus ainsi que les 2 durcissements issus de l'audit `v1.1.0` (plancher de variance multivarié `L=64` et consensus intra-ex-aequo $B=20$) ont été implémentés dans le package modulaire **`src/universal_log/` (`v8.12.0`, 21 modules DAG)** et compilés dans le monolithe racine synchronisé **`Universal-Log-V8-12-0-Agents-Monolith-tension-grammar.py`** (`scripts/build_monolith.py --check` vert, **118/118** `--self-test` passés sur le package ET sur le monolithe, **8/8** tests unitaires et de parité dans `tests/test_universal_log_v812.py`) :

| Recommandation / Constat | Statut `v8.12.0` | Preuve mesurée (`results/audit/v812_comparative_validation.json`) |
| :--- | :---: | :--- |
| **C1 — Bug statique Contrôle × Cible** | **RÉSOLU** | Tri réel `argsort(kind="stable")` sur les 56 couples dirigés (incluant contrôle en cible) ; 28/42 (**66,7 %**) désaccords corrigés sur Ising $L=64$. |
| **C2 — Graine `hash()` non déterministe** | **RÉSOLU** | `zlib.crc32` vérifié identique entre `PYTHONHASHSEED=1` et `99999`. |
| **C3 — `pdist` $O(n^2)$ dans `_tg_levina_bickel_dim`** | **RÉSOLU** | `cKDTree` $O(n\log n)$ : `max_abs_diff = 0,0` sur `TCGA-BRCA` ($n=976$), accélération **×9,2** (`57,57 ms → 6,25 ms`). |
| **C4 — `p_maxT_global` + BH-FDR inter-couples** | **RÉSOLU** | `confirmatory_verdict`, `q_bh_maxT` et diagnostic de résolution Théorème 1 exposés nativement ; 7/56 couples confirmés à $q_{\text{BH}}=0,040$ sur `longitudinal_epi_icu_usa` ($M=199$) vs 0/56 sur `longitudinal_null_ar1_n150`. |
| **C5 — Repliement de branche (Théorème 2) & Effondrement `L=64`** | **RÉSOLU** | `detect_control_folding_risk()` identifie les courbes unimodales à $10^{-6}$ près et signale en direct le couple replié `new_cases -> icu` ; plancher $\eta=0,10$ réduit l'erreur multivariée `L=64` **×8,5** ($T_0 : 1,672 \to 2,339$, erreur $0,597 \to 0,070$). |
| **C6 — Ex-aequo quantifiés & `describe_limits()`** | **RÉSOLU** | Consensus automatique $B=20$ si `unique_ratio < 0,60` ; `describe_limits()` corrigé (**29/29 agents actifs, 0 stub** ; `Danco` vérifié fini). |

### Nouveau Constat d'Audit Longitudinal (`C7 — Sensibilité de Bord de Katz sous IAAFT Circulaire`)
- Sur le contrôle négatif longitudinal stationnaire AR(1) fortement autocorrélé (`longitudinal_null_ar1_n150`, $\phi=0,78, n=150$), la Couche A (`0/56`), la Couche B (`0/87`) et la FDR inter-couples Couche C (`0/56`, $q_{\min}=0,140$) atteignent **0,0 % de faux positifs**.
- Toutefois, le taux marginal intra-couple `p_maxT_global <= 0.03` atteint **5/56 (8,9 %)**, et les **2 seuls faux positifs à $p=0,005$ sur l'axe chronologique canonique `time_idx`** ont tous deux pour agent pilote **`Katz`** (`iaaft_boundary_sensitive=True` documenté en `v8.11.2`).
- **Résolution implémentée et vérifiée en `v8.13.0`** (`scripts/08_run_v813_katz_audit.py`, `results/audit/v813_katz_longitudinal_audit.json`, Figure 10) : `compute_maxT_global_pvalue()` exclut désormais automatiquement `Katz` dès que $|\hat{\phi}_1| > 0,50$ sous IAAFT circulaire (en conservant `Katz` en descriptif Voie 2 et sur séries faiblement autocorrélées). En comparaison appariée sur les mêmes $M=199$ substituts :
  - `longitudinal_null_ar1_n150` : les faux positifs au plancher $p=0,005$ passent de **2 à 0**, $q_{\min}^{\text{BH}}$ **double (`0,140 → 0,280`)**, et 0 couple reste piloté par `Katz`. Deux paires conservent une légère sensibilité secondaire de bord circulaire (`Sevcik` $p=0,010$, `Autocorr1` $p=0,025$), motivant l'IAAFT à extrémités appariées en `v8.14`.
  - `longitudinal_epi_icu_usa` : **6/56 couples** restent confirmés sous BH-FDR ($q_{\text{BH}}=0,0467$) avec **zéro dépendance à `Katz`** (`Sevcik`, `GrassbergerProcaccia`, `PCA_Participation`, `BoxCounting`, `CorrelationD2`).
- **Audit indépendant en environnement vierge (Mistral Vibe)** : un audit tiers sur copie isolée a confirmé 100 % des chiffres, détecté une erreur de collecte `pytest` nu sur `from scripts.build_monolith` et l'absence de `pip install --no-deps -e .` en CI/README ; tous ces points ont été corrigés et vérifiés en `pytest.exe` nu (`20/20` tests + `120/120` self-tests en CI).
