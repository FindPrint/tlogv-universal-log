# LIVRE BLANC SCIENTIFIQUE — Étude Multi-Domaines `TLogV` (`UNIVERSAL_LOG v8.11.3`)

## Rotation Exhaustive Contrôle × Cible, Flux Peu Communs et Ablation Bidirectionnelle (*Enlever / Ajouter*) sur Ising Classique, Ising Quantique (TFIM), Cancers Multi-Échelles Réels et Contrôles Nuls $H_0$

| Métadonnée | Valeur |
| :--- | :--- |
| **Version de l'étude** | `TLogV Study v1.1.0` (édition durcie pour revue par les pairs ; version anglaise : [WHITE_PAPER_TLOGV_EN.md](WHITE_PAPER_TLOGV_EN.md)) |
| **Moteur canonique immuable** | `Universal-Log-V8-11-3-Agents-Monolith-tension-grammar.py` (`v8.11.3-universal-agents`) |
| **SHA-256 moteur canonique** | `6d1b7b6c0729aeec2e7b03f4dce81d74bbd1ba3830fae6926b921d66ca2271e6` |
| **Date d'exécution** | 2026-12-06 UTC |
| **Graine maître (`MASTER_SEED`)** | `42` (hachage déterministe `zlib.crc32` indépendant de `PYTHONHASHSEED`) |
| **Systèmes canoniques (13)** | 3 Ising 2D classiques ($L=16,32,64$) · 4 Ising 1D quantiques TFIM ($N=8,10,12,14$) · 4 cohortes de cancers réels (UCI WDBC, TCGA-COADREAD, TCGA-LUAD, TCGA-BRCA) · 2 contrôles négatifs $H_0$ (`n=80` + `n=500`) |
| **Volume expérimental total** | **728** analyses `UNIVERSAL_LOG` (Couche A) · **1 131** scans multivariés Cholesky (Couche B) · **6 526** états TG-29 + TG-4 (Couche C) · **4 368** transitions *Enlever* · **1 040** transitions *Ajouter* · **390** déblocages de rôles · **+1 176** états $H_0$ multi-graines ($n=80$, 4 graines poolées) · **+546** états de contrôle aléatoire anti-biais WDBC · **260** tirages de consensus intra-ex-æquo ($B=20$) |
| **Vérification & portabilité** | **8/8 tests `pytest` réussis (1,67 s)** · **100 % invariance P3 (728/728)** · **0 % faux positifs Couches A/B sur $H_0$ (`n=80` & `n=500`)** · **Accord $M=33$ vs $M=99$ : 97,1 % ($\kappa = 0.951$)** · `pyproject.toml` + `requirements.lock.txt` |

---

## Résumé Exécutif

Ce Livre Blanc présente une évaluation systématique, reproductible par construction et auditée de manière indépendante du cadre **domain-agnostic** `UNIVERSAL_LOG v8.11.3` (détection multi-canaux falsifiée, 29 agents estimateurs holographiques Voie 2 et grammaire de tension contextuelle) à travers **13 systèmes** couvrant deux domaines physiques exacts, quatre cohortes oncologiques réelles multi-échelles (zéro imputation, zéro donnée synthétique) et deux contrôles négatifs $H_0$ calibrés aux tailles des deux domaines ($n=80$ et $n=500$).

Afin de respecter strictement les standards de la revue par les pairs, l'étude est structurée en **deux volets explicitement séparés** :
- **Volet Confirmatoire** : récupération des points critiques exacts ($T_c^{\text{Onsager}} = 2.2692$, $g_c^{\text{Pfeuty}} = 1.0000$), vérification de cohérence numérique interne CFT $c=1/2$ en $O(N^{-4})$ sur $N \in \{8, 10, 12, 14\}$, calibration $H_0$ double échelle (`n=80` sur 4 graines poolées = 1 344 transitions et `n=500` = 336 transitions), quantification du bug d'ordre statique amont, audit de résolution $M=33$ vs $M=99$, équivalence bit-à-bit `cKDTree` et démonstration formelle du **Théorème du Repliement de Branche**.
- **Volet Exploratoire & Générateur d'Hypothèses** : application transversale sur 4 cohortes cancéreuses réelles (UCI WDBC $n=569$, TCGA-COADREAD $n=343$, TCGA-LUAD $n=467$, TCGA-BRCA $n=976$), enrichissement par 3 flux peu communs sélectionnés selon des critères explicites, audit anti-biais de sélection sur WDBC (contre 3 tirages aléatoires de 3 colonnes réelles inutilisées), et filtrage par consensus intra-ex-æquo ($B=20$) sur les axes cliniques quantifiés. **Tous les résultats oncologiques sont strictement associatifs (ruptures distributionnelles le long de covariables transversales) et ne constituent en aucun cas des preuves causales ou des outils diagnostiques.**

### Principaux résultats consolidés (`v1.1.0`)

1. **Contrôle à double niveau sur la Couche C (`p_maxT_global` FWER intra-couple + BH-FDR inter-couples)** : L'adoption du critère FWER intra-couple `p_maxT_global <= 0.03` abaisse le taux de faux positifs sur `null_gaussian_n80` de 8,9 % (test séquentiel marginal) à **0,00 % sur `FULL`** (**0,45 %** sur 4 graines poolées) et **1,49 %–2,01 %** en ablation *Enlever* (**3,57 %** sur `null_gaussian_n500`). Sous ce critère FWER, **10 systèmes structurés sur 11** (les 3 Ising classiques, les 4 TFIM quantiques, WDBC, TCGA-COADREAD et TCGA-BRCA) dépassent très significativement les deux contrôles nuls ($q_{\text{BH}} \in [1.0\times 10^{-19},\ 1.5\times 10^{-3}]$), tandis que **TCGA-LUAD** reste proprement nul (**0,0 %** en `FULL`, **2,4 %** en ablation, $q = 0.87$).
2. **Ising 2D classique ($L = 16, 32, 64$)** : Convergence directe vers $T_c^{\text{Onsager}} = 2.2692$ ($T_0 = 2.2747$ sur `energy`, erreur $0.0055$), scaling de taille finie très net dans TG-29 (`NULL`: $85.7\% \to 57.1\% \to 35.7\%$, basculement *Enlever*: $19.6\% \to 34.5\% \to \mathbf{42.6\%}$, $q_{\text{BH}} = 4.3\times 10^{-22}$), rôle prépondérant des flux peu communs `binder_cumulant` (47,6 %, #1 ex æquo) et `cross_susceptibility`, et recalibrage du seuil multivarié sur $T_0 = 2.2747$ lors de l'ajout de `+cluster_shannon_entropy`.
3. **Ising 1D quantique TFIM ($N = 8, 10, 12, 14$)** : Vérification de cohérence interne CFT $c=1/2$ avec pente log-log mesurée exactement égale à **$-4.00$** (erreur $3.93\times 10^{-6}$ pour $N=14$). Paradoxe de saturation non-linéaire sous TG-29 (`NONLINEAR_STRUCTURE`: $91.1\% \to 94.6\% \to 96.4\% \to \mathbf{100.0\%}$, basculement TG-29 tombant à 0,9 %), compensé par la forte résolution de TG-4 (**39,3 %** sur $N=14$) et du critère `p_maxT_global` (**14,9–24,1 %**). Les moteurs TG-29 et TG-4 sont statistiquement orthogonaux ($\kappa \in [-0.01, +0.19]$).
4. **Cancers réels multi-échelles (associations transversales zéro-fuite & filtrage de robustesse)** :
   - **TCGA-COADREAD ($n=343$)** : Le flux peu commun `msi_mantis_score` confirme 8/8 ruptures multivariées et localise à l'aveugle un seuil médian $T_0 = \mathbf{0.4396}$ (compatible avec le seuil publié MANTIS $\ge 0.40$), associé à une forte séparation des sous-types moléculaires MSI-H vs CIN (0,34 % vs 96,0 %, OR = 7 008, $p = 4.72\times 10^{-55}$). L'ablation *Enlever* TG-29 atteint 13,4 % ($q_{\text{BH}} = 0.0117$ contre le contrôle nul apparié $n=500$).
   - **UCI WDBC ($n=569$)** : Précision équilibrée de 85,3 % (`mean_radius`, $p = 6.15\times 10^{-78}$) et 83,0 % (`pleomorphism_area_ratio`*, $p = 9.79\times 10^{-65}$). Le contrôle anti-biais de sélection contre 3 tirages aléatoires de 3 colonnes réelles inutilisées montre un avantage numérique cohérent mais modéré des 3 invariants biophysiques choisis (**23,8 % vs 16,1 %** en ablation TG-29, $p_{\text{Fisher}} = 0.061$ ; **19,6 % vs 15,5 %** en `FULL p_maxT`), mais une parité sur `p_maxT` *Enlever* (**18,3 % vs 17,7 %**, $p = 0.89$) — montrant honnêtement que l'enrichissement contextuel sur WDBC provient en grande partie du couplage biologique intrinsèque de toutes les variables morphométriques.
   - **TCGA-BRCA ($n=976$)** : Deux couples Grade A, dont `tmb_nonsynonymous -> buffa_hypoxia_score` ($T_0 = 0.867$, associé à un enrichissement de $16.6\times$ du sous-type `BRCA_Basal`, $p = 5.42\times 10^{-17}$).
   - **Filtre critique de consensus intra-ex-æquo ($B=20$)** : Sur les 13 couples cancéreux non-nuls reposant sur un axe de contrôle quantifié (`unique_ratio < 60%`), **seuls 3 couples** dépassent le seuil de robustesse $\ge 80\%$ en non-nul (`COADREAD: aneuploidy -> msi_mantis` à **100 % / 90 % `p_maxT`**, `COADREAD: tbl -> msi_mantis` à **90 %**, et `BRCA: buffa_hypoxia -> tbl` à **85 %**, plus `COADREAD: tmb -> msi_mantis` à **95 % `p_maxT`**), tandis que 9/13 se révèlent sensibles à l'ordre arbitraire des ex-æquo.
5. **Preuves méthodologiques & correction de bug amont** : Preuve formelle du **Théorème du Repliement de Branche** (artefacts Grade A à $10^{-6}$ près sur la borne de fenêtre des axes unimodaux) et correction du bug d'ordre statique de `run_contextual_tension_grammar` (qui altérait jusqu'à **83,3 %** des verdicts sur $L=64$).

---

## 1. Introduction, Principes Épistémologiques et Architecture Confirmatoire vs Exploratoire

L'analyse non supervisée des transitions de régime dans des systèmes complexes multiflux soulève deux risques symétriques : (i) manquer des couplages critiques en figeant un seul axe de contrôle et des observables canoniques, et (ii) générer des faux positifs par multiplicité massive ou biais de sélection. Le cadre `UNIVERSAL_LOG v8.11.3` impose huit principes invariants (**P1–P8**) :
- **P1** : Zéro nom de domaine ni heuristique métier dans le code d'analyse.
- **P2** : Zéro poids manuel (pondération inverse-variance par stabilité ou poids égaux).
- **P3** : Invariance stricte au renommage des colonnes (direction empirique par le signe du $d$ de Cohen).
- **P4** : Absence de *prior* harmonique.
- **P5** : Falsification prioritaire (permutations, bruit blanc, substituts AR(1)/ARIMA(1,1,0) de Marriott–Pope, substituts IAAFT, *split-half*, *walk-forward* strictement causal).
- **P6** : Taille d'effet, IC 95 % et $p$-valeur, jamais un score composite nu.
- **P7** : Reproductibilité cryptographique intégrale (graines, manifestes, SHA-256).
- **P8** : Les indicateurs de complexité sont des diagnostics calibrés, jamais des preuves causales.

### Séparation explicite : Volet Confirmatoire vs Volet Exploratoire

| Volet | Systèmes & Analyses | Statut épistémologique | Contrôle de multiplicité & biais |
| :--- | :--- | :--- | :--- |
| **Confirmatoire** | Ising 2D ($L=16,32,64$), TFIM 1D ($N=8,10,12,14$), Contrôles nuls $H_0$ (`n=80` $\times$ 4 graines & `n=500`), Bug ordre statique, Audit $M=33$ vs $M=99$, Théorèmes 1–5 | Hypothèses physiques/mathématiques à vérité terrain exacte pré-spécifiée | Tests exacts de Fisher + BH-FDR, calibration $H_0$ empirique ($\text{SE} = 0.74\%$), `p_maxT_global` FWER |
| **Exploratoire / Générateur d'hypothèses** | Cohortes transversales cancéreuses (WDBC, TCGA-COADREAD, TCGA-LUAD, TCGA-BRCA), sélection guidée par domaine des 3 flux peu communs, validation post-hoc sur labels cliniques retenus hors analyse | Associations statistiques transversales à répliquer sur cohortes prospectives indépendantes | Critères de sélection explicites ($|\rho| < 0.75$, cas complets, non-standard), contrôle anti-biais contre 3 tirages aléatoires WDBC, consensus intra-ex-æquo ($B=20$, seuil $\ge 80\%$), contrôle $H_0$ apparié en taille (`n=500`) |

---

## 2. Cadre Mathématique, Spécifications Formelles et Preuves (Théorèmes 1 à 5)

### 2.1 Spécification formelle de `grade_evidence` (Grades A / B / C / D — Couche A)

Conformément à l'implémentation exacte du monolithe canonique (`grade_evidence`, lignes 4537–4708 de `Universal-Log-V8-11-3-Agents-Monolith-tension-grammar.py`), chaque couple dirigé $(c, y)$ en Couche A est évalué selon **5 vérifications primaires** et **5 règles de falsification / plafonnement dur** :

| Composante | Critère exact du monolithe (`v8.11.3`) | Effet en cas d'échec |
| :--- | :--- | :--- |
| **1. Taille d'effet** (`ok_d`) | $\|d_{\text{Cohen}}\| \ge 0.50$ | Décrémente `n_ok` |
| **2. Significativité corrigée** (`ok_p`) | $p_{\text{channel\_adjusted}} \le 0.05$ (Holm multi-canaux sur scan corrigé) | **Plafond dur : Grade D** |
| **3. Stabilité multi-fenêtres** (`ok_stab`) | `multi_window.stability` $\ge 0.60$ | **Plafond dur : Grade C** |
| **4. Walk-forward causal** (`ok_wf`) | `mean_f1` $\ge 0.50$ **et** `n_splits_used` $\ge 2$ | **Plafond dur : Grade C** |
| **5. Nulls non-spécifiques** (`ok_white`, `ok_perm_ctrl`, `ok_shuffled`) | $\|d_{\text{null}}\| < 0.50 \cdot \|d_{\text{obs}}\|$ sur bruit blanc, contrôle permuté et cible mélangée | **Plafond dur : Grade C** |
| **6. Substituts autocorrélés** (`ok_ar1`) | Si $\hat{\phi} \ge 0.65$ ou modèle `ARIMA(1,1,0)`, exige $p_{\text{ar1\_scan}} \le 0.05$ | **Plafond dur : Grade C** (ou **Grade D** si combiné à instabilité/WF/white/split-half) |
| **7. Cohérence *split-half*** (`not opp_sig`) | Absence d'effets significatifs de signes opposés entre les deux moitiés | **Plafond dur : Grade C** (ou **Grade D** si combiné à instabilité) |
| **8. Garde tendance monotone** (`is_strong_monotone`) | Si $\|\rho_{\text{Spearman}}(c, y)\| \ge 0.85$ : `level_shift` plafonné à **Grade C** ; autres détecteurs (`slope_break`, `volatility_shift`, etc.) plafonnés à **Grade B** | Empêche d'appeler une pente lisse un saut de niveau Grade A |

Attribution finale avant plafonds durs : **Grade A** si `n_ok == 5` et aucune raison d'alerte (`reasons == []`) ; **Grade B** si `n_ok >= 4` ; **Grade C** si `n_ok == 3` ; **Grade D** sinon ou en cas d'échec composé.

---

### 2.2 Combinatoire exacte des trois couches (dont preuve d'exhaustivité de la Couche B)

Pour chaque système disposant de $K = 8$ flux ($\mathcal{F}_{\text{full}} = \mathcal{F}_{\text{std}} \cup \mathcal{F}_{\text{unc}}$, $|\mathcal{F}_{\text{std}}|=5$, $|\mathcal{F}_{\text{unc}}|=3$), le treillis d'ablation comporte **13 sous-ensembles** :
- `FULL` ($|S|=8$) : 1 sous-ensemble,
- `STD_BASELINE` ($|S|=5$) : 1 sous-ensemble,
- `ADD_<u>` ($|S|=6$) : 3 sous-ensembles ($\mathcal{F}_{\text{std}} \cup \{u_i\}$),
- `REMOVE_<f>` ($|S|=7$) : 8 sous-ensembles ($\mathcal{F}_{\text{full}} \setminus \{f_j\}$ ; noter que les 3 retraits de flux peu communs coïncident exactement avec les 3 ajouts de paires de flux peu communs, complétant le treillis booléen $2^3 = 8$ de $\mathcal{F}_{\text{unc}}$).

| Couche | Opérateur | Variables d'indexation | Compte exhaustif / système | Total (13 systèmes) |
| :--- | :--- | :--- | :---: | :---: |
| **Couche A** | `UNIVERSAL_LOG.analyze()` | $(c, y) \in \mathcal{F}_{\text{full}}^2,\ c \neq y$ | $8 \times 7 = \mathbf{56}$ | **728** |
| **Couche B** | `scan_multivariate_channels()` | $(S, c)$ avec $c \in S$ (**pas de cible unique $y$** : tous les flux $S \setminus \{c\}$ sont scannés conjointement) | $1\cdot 8 + 1\cdot 5 + 3\cdot 6 + 8\cdot 7 = \mathbf{87}$ | **1 131** |
| **Couche C** | Grammaire contextuelle TG-29 + TG-4 | $(S, c, y)$ avec $c, y \in S,\ c \neq y$ et contexte $\mathcal{C} = S \setminus \{c, y\}$ | $56 + 20 + 3\cdot 30 + 8\cdot 42 = \mathbf{502}$ | **6 526** |

*Clarification importante (Couche B)* : Contrairement à un scan univarié, le scan multivarié Cholesky évalue simultanément le vecteur complet des flux restants $S \setminus \{c\}$ le long de l'axe $c$. Il n'existe donc pas de degré de liberté supplémentaire sur une cible $y$, et **87 états/système ($1\,131$ au total) constituent 100,0 % de l'espace combinatoire**.

---

### 2.3 Formulation contextuelle & Théorèmes 1 à 5

Pour tout état $(S, c, y)$ de la Couche C, on définit la permutation stable de tri croissant $\pi_c$, le résidu contextuel de Ridge $r_{y \mid \mathcal{C}}^{(c)} = y_c - X_c (X_c^\top X_c + \lambda I_p)^{-1} X_c^\top y_c$ avec $\lambda = 10^{-6}\max(1, \operatorname{Tr}(X_c^\top X_c)/p)$, évalué simultanément par **TG-29** (29 agents, IAAFT $M=33$, donnant `verdict_tg29` et le critère FWER intra-couple `p_maxT_global`) et **TG-4** (4 ancres, permutations de blocs $B=100$, $b=3$).

- **Théorème 1 (Plancher de résolution IAAFT et borne inter-couples BH-FDR)** :
  Avec $M$ substituts indépendants, $p_{\min} = \frac{1}{M+1} \le \alpha \iff M \ge \lceil \alpha^{-1}-1 \rceil$, soit $M_{\min}=33$ pour $\alpha=0.03$ ($p_{\min}=0.02941$). De plus, lors d'une correction BH-FDR inter-couples sur $K(K-1)=56$ couples dont $k$ atteignent le plancher $p_{\min}$, la plus petite $q$-valeur mathématiquement atteignable est :
  $$q_{\min}^{\text{BH}}(k, M) = \frac{56}{k(M+1)}$$
  Pour $M=33$, atteindre $q_{\text{BH}} \le 0.05$ requiert $k \ge 33$ couples actifs simultanés (atteint sur Ising $L=64$ et TFIM $N=8..14$, mais mathématiquement hors de portée pour une cohorte cancéreuse parcimonieuse où $k \in [3, 11]$, expliquant $\min q_{\text{BH}} \in [0.15, 0.33]$ et démontrant que le criblage confirmatoire couple-par-couple sur cohortes biomédicales requiert $M \ge 199$). Sur 35 couples canoniques, l'audit $M=33$ vs $M=99$ confirme **97,1 % d'accord exact ($\kappa = 0.951$)**. $\square$

- **Théorème 2 (Théorème du Repliement de Branche sous Rotation d'un Axe Non-Monotone)** :
  Si $c = f(x)$ est une observable unimodale non-monotone sur $[x_{\min}, x_{\max}]$ encadrant $x_c$ avec $f(x_{\min}) \neq f(x_{\max})$, alors le tri croissant selon $c$ est univalué sur $[\min(f(x_{\min}), f(x_{\max})), c^*)$ et devient brutalement bivalué à $c^* = \max(f(x_{\min}), f(x_{\max}))$, intercalant les deux phases opposées et créant un saut **Grade A** exactement localisé sur la borne arbitraire de fenêtre $c^*$ (et non en $f(x_c)$). Vérifié à $10^{-6}$ près : $\chi_F(g_{\min}=0.10) = 0.063131$, $C(g_{\max}=2.50) = 0.174638$, $\chi(T\approx 3.18) = 0.877534$. $\square$

- **Théorème 3 (Non-Invariance Directionnelle et Bug d'Ordre Statique)** :
  Les estimateurs séquentiels (`PermutationEntropy`, `Higuchi`, `LevinaBickel` en plongement temporel, spectre FFT IAAFT) ne commutent pas avec la permutation de tri $\pi_c$. Le défaut du monolithe amont (lignes 9301–9308, recopiant le verdict d'ordre canonique sans re-trier) altère jusqu'à **83,3 %** des verdicts sur Ising $L=64$ et **16,7 %–21,4 %** sur les cancers. $\square$

- **Théorème 4 (Borne du Taux de Basculement sous $H_0$)** :
  Pour un test binaire de taux de faux positifs marginal $p$ et de corrélation résiduelle $\rho_V \ge 0$ entre $V_{\text{full}}$ et $V_{-f}$, $q_{\text{flip}} = 2p(1-p)(1-\rho_V) \le 2p(1-p)$. Vérifié sur $H_0$ `n=80` poolé (4 graines, 1 344 transitions) : $p_{\text{TG29}} = 6.70\% \implies 2p(1-p) = 12.5\%$, observé = **8,11 % ± 0,74 %** ; $p_{\text{maxT}} = 0.45\% \implies$ observé = **2,01 % ± 0,38 %**. $\square$

- **Théorème 5 (Équivalence Bit-à-Bit `cKDTree` vs `pdist` pour Levina-Bickel TG-4)** :
  La recherche des $(k+1)$ plus proches voisins par `scipy.spatial.cKDTree` abaisse la complexité de $O(n^2)$ à $O(n \log n)$ avec erreur absolue maximale vérifiée strictement égale à **`0.0`**. $\square$

---

## 3. Systèmes, Critères de Sélection des Flux Peu Communs et Validation Physique

### 3.1 Critères explicites de sélection des 3 flux peu communs ($\mathcal{F}_{\text{unc}}$)
Afin de prévenir tout *p-hacking* implicite, chaque triplet de flux peu communs a été sélectionné *avant* exécution des couches A–C selon quatre critères transparents : (1) disponibilité stricte en cas complets sans imputation, (2) absence de quasi-colinéarité linéaire ($|\rho_{\text{Spearman}}| < 0.75$ vis-à-vis des 5 flux standards ; par exemple `PFS_MONTHS` a été écarté de TCGA car $\rho = 0.963$ avec `OS_MONTHS` dans BRCA), (3) caractère non standard par rapport aux observables canoniques du domaine, et (4) signification physique, informationnelle ou microenvironnementale autonome. Sur WDBC, ce choix est explicitement testé contre 3 tirages aléatoires de 3 colonnes réelles inutilisées (Section 5.4).

### 3.2 Validation physique exacte (Ising 2D Classique & TFIM 1D $N=8, 10, 12, 14$)

![Validation Physique Exacte : Ising 2D Classique & Ising 1D Quantique TFIM](../results/figures/fig01_physics_validation_ising.png)

- **Ising 2D Classique** (Swendsen-Wang exact, 80 températures uniformes $T \in [1.50, 3.20]$) : $T_{\chi_{\max}} = T_{C_v,\max} = T_{\chi_{EM},\max} = \mathbf{2.2747}$ pour $L=64$ (erreur $0.0055$ vs Onsager $2.2692$), cumulant de Binder universel $U_4(T_c) = 0.6112$ ($L=32$, théorie $0.6107$).
- **Ising 1D Quantique TFIM** (Diagonalisation exacte Lanczos, 80 champs uniformes $g \in [0.10, 2.50]$) :
  - Vérification de **cohérence numérique interne** vis-à-vis du développement CFT $c=1/2$ ($e_0(g=1, N) = -4/\pi - \pi/(6N^2) + O(N^{-4})$) : erreur $3.69\times 10^{-5}$ ($N=8$) $\to 1.51\times 10^{-5}$ ($N=10$) $\to 7.28\times 10^{-6}$ ($N=12$) $\to \mathbf{3.93\times 10^{-6}}$ ($N=14$), soit une pente log-log de **$-4.00$** (théorie $-4.00$, Figure 8D). *(Note d'audit : sur 4 petites tailles finies, il s'agit d'une vérification de cohérence interne de l'ED, et non d'une preuve indépendante de scaling asymptotique.)*
  - Pic de susceptibilité de fidélité $\chi_F(g)$ convergeant vers $g_c = 1.000$ : $0.9203\ (N=8) \to 0.9506\ (N=10,12) \to \mathbf{0.9810}\ (N=14)$ ; théorème de Hellmann–Feynman vérifié à $\le 4.59\times 10^{-4}$.

---

## 4. Résultats Empiriques Complets sur les 13 Systèmes

### 4.1 Rotation Exhaustive Contrôle × Cible et Contrôle FWER `p_maxT_global`

![Rotation Exhaustive Controle x Cible : Grades UNIVERSAL_LOG](../results/figures/fig02_rotation_grade_heatmaps.png)

![Grammaire de Tension Contextuelle TG-29 : Verdicts & Tension Gap](../results/figures/fig03_contextual_grammar_heatmaps.png)

#### Tableau Maître 1 — Synthèse Trans-Domaines (13 Systèmes, Couches A, B & C)

| Domaine | Systèmes | Couche A Grade A/B (%) | Invariance P3 | Couche C `FULL` TG-29 `NL` / `DIM` (%) | Couche C `FULL` FWER `p_maxT<=0.03` (%) | TG-4 Non-Nul (%) | $\kappa$ (TG-29 vs TG-4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ising 2D Classique** ($L=16,32,64$) | 3 | 13,7 % | **100 %** | 11,9 % / 28,6 % | **37,5 %** ($12.5 \to 41.1 \to 58.9\%$) | 19,6 % | $-0.008$ |
| **Ising 1D Quantique** ($N=8,10,12,14$) | 4 | 19,6 %* | **100 %** | **95,5 %** / 4,0 % | **84,8 %** | 16,5 % | $+0.006$ |
| **Cancers Réels** (WDBC + 3 TCGA) | 4 | 0,9 % | **100 %** | 2,2 % / 10,3 % | **8,5 %** (WDBC 19,6 %, COAD 8,9 %, BRCA 5,4 %, LUAD **0,0 %**) | 15,2 % | $+0.186$ |
| **Contrôles Négatifs $H_0$** (`n=80` & `n=500`) | 2 | **0,0 %** (0/112) | **100 %** | **1,8 %** / 5,4 % | **1,8 %** (`n=80`: **0,0 %**, `n=500`: 3,6 %) | 9,8 % | $-0.010$ |

*\*En Ising quantique, 100 % des Grade A de Couche A résultent du Théorème 2 (Repliement de branche sur axes unimodaux $\chi_F, C_{01}$).*

---

### 4.2 Ablation Bidirectionnelle (*Enlever / Ajouter*) : Double Lecture TG-29 Marginal, FWER `p_maxT_global` et TG-4

![Ablation Exhaustive Enlever : Taux de Basculement et Importance par Flux](../results/figures/fig04_remove_one_ablation_landscape.png)

![Ablation Forward Ajouter : Apport des Flux Peu Communs](../results/figures/fig05_add_one_uncommon_impact.png)

![Derive du Seuil Multivarie sous Ablation Enlever / Ajouter](../results/figures/fig07_multivariate_ablation_drift.png)

#### Tableau Maître 2 — Ablation *Enlever* (`FULL -> REMOVE_f`, 336 transitions/système) sous TG-29, FWER `p_maxT_global` et TG-4

| Système | `FULL` `p_maxT<=0.03` | *Enlever* `p_maxT` (%) | $q_{\text{BH}}$ `p_maxT` vs $H_0$ (`n=80` / `n=500`) | *Enlever* TG-29 (%) | $q_{\text{BH}}$ TG-29 vs $H_0$ apparié | *Enlever* TG-4 (%) | *Ajouter* 1 Unc `p_maxT` (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ising_classical_L16` | 12,5 % | **20,5 %** | $8.6\times 10^{-17}$ / $6.4\times 10^{-12}$ | **19,6 %** | $6.2\times 10^{-4}$ | **18,2 %** | **38,3 %** |
| `ising_classical_L32` | 41,1 % | **25,3 %** | $8.9\times 10^{-22}$ / $2.9\times 10^{-16}$ | **34,5 %** | $1.9\times 10^{-14}$ | **25,6 %** | **25,0 %** |
| `ising_classical_L64` | 58,9 % | **28,9 %** | $1.2\times 10^{-25}$ / $1.0\times 10^{-19}$ | **42,6 %** | $4.3\times 10^{-22}$ | **35,1 %** | **28,3 %** |
| `ising_quantum_N8` | 89,3 % | **16,4 %** | $1.3\times 10^{-12}$ / $2.1\times 10^{-8}$ | 10,7 % | $0.628$ | **27,7 %** | **28,3 %** |
| `ising_quantum_N10` | 85,7 % | **15,5 %** | $8.6\times 10^{-12}$ / $9.8\times 10^{-8}$ | 7,1 % | $1.000$ | **25,3 %** | **33,3 %** |
| `ising_quantum_N12` | 75,0 % | **24,1 %** | $1.3\times 10^{-20}$ / $3.1\times 10^{-15}$ | 5,4 % | $1.000$ | **22,6 %** | **21,7 %** |
| `ising_quantum_N14` | 89,3 % | **14,9 %** | $2.9\times 10^{-11}$ / $2.6\times 10^{-7}$ | 0,9 % | $1.000$ | **39,3 %** | **16,7 %** |
| `cancer_wdbc_morphometry` | 19,6 % | **17,3 %** | $1.9\times 10^{-13}$ / $4.4\times 10^{-9}$ | **20,8 %** | **$6.5\times 10^{-7}$** | 11,6 % | **26,7 %** |
| `cancer_tcga_coadread` | 8,9 % | **9,5 %** | $2.3\times 10^{-6}$ / **$1.5\times 10^{-3}$** | **13,4 %** | **$0.0117$** | 6,8 % | **11,7 %** |
| `cancer_tcga_brca` | 5,4 % | **14,3 %** | $1.0\times 10^{-10}$ / **$6.8\times 10^{-7}$** | 11,3 % | $0.0756$ | 6,2 % | **10,0 %** |
| `cancer_tcga_luad` | **0,0 %** | **2,4 %** | $0.289$ / **$0.872$ (NS)** | **5,7 %** | $1.000$ (NS) | 4,8 % | **3,3 %** |
| `null_gaussian_n80` (4 graines) | **0,0 %** (0,45 %) | **1,49 %** (2,01 % ± 0,38 %) | — | **9,8 %** (8,11 % ± 0,74 %) | — | 8,6 % (4,69 %) | **0,0 %** |
| `null_gaussian_n500` | **3,6 %** | **3,57 %** ± 1,01 % | — | **7,14 %** ± 1,40 % | — | 5,36 % | **3,3 %** |

**Lecture décisive du Tableau Maître 2** :
- Le passage au critère FWER intra-couple `p_maxT_global` résout simultanément deux limites de la v1.0 : (i) il lève la saturation en Ising quantique (les 4 tailles $N=8..14$ deviennent hautement significatives à $q_{\text{BH}} \le 2.6\times 10^{-7}$), et (ii) il fait ressortir nettement l'ablation sur **WDBC**, **TCGA-COADREAD** et **TCGA-BRCA** ($q_{\text{BH}} \le 0.0015$ contre le contrôle nul apparié $n=500$), tout en maintenant **TCGA-LUAD** au niveau du bruit nul ($q = 0.87$).
- **Sur la Couche B (Figure 7) et limite architecturale assumée sur `ising_classical_L64`** : Sur l'axe canonique `temperature` de `L=64`, la méthode affiche **0/7 Grade A/B** en Couche A et un seuil multivarié `mv_full_T0 = 1.672` (erreur $0.60$ vs $T_c = 2.2692$). L'inspection détaillée des diagnostics montre qu'il ne s'agit **pas** d'une dégradation de la physique ni de la Couche C (qui progresse monotonement de $L=16 \to 64$ jusqu'à 58,9 % sous `p_maxT`), mais de **deux limites architecturales conservatrices de `UNIVERSAL_LOG` à grande taille** que nous assumons explicitement :
  1. *Plafonnement monotone et ARIMA en Couche A* : `binder_cumulant` réussit **9/9 contrôles de falsification** ($d = -4.96$, $p = 0.0105$) mais est plafonné au Grade C par la garde monotone $|\rho| \ge 0.85$ ; `energy` ($T_0 = 2.2747$, erreur $0.0055$) et `cluster_shannon_entropy` ($T_0 = 2.2532$, erreur $0.0160$) réussissent 8/9 contrôles et ne sont plafonnés que par l'autocorrélation $\phi \to 0.99$ face au null `ARIMA(1,1,0)`.
  2. *Effondrement de variance pré-critique en Couche B* : à $L=64$, les pics de susceptibilité (`cross_susceptibility`, `heat_capacity`, `susceptibility`) deviennent si étroits que leur variance dans l'aile basse température $[1.50, 1.70]$ s'effondre, attirant le maximum de $d$ glissant au bord gauche de fenêtre ($i = w = 8 \implies T = 1.672$). Fait rassurant, le falsificateur Cholesky **rejette correctement** cet artefact (`rejected_autocorrelated_null`, $p_{\text{surr}} = 0.79$) ; le retrait de `-cross_susceptibility` ou `-heat_capacity`, ou l'ajout de `+cluster_shannon_entropy` à `STD`, recalibre immédiatement le seuil multivarié sur **$T_0 = 2.2747$** (à $0.0055$ d'Onsager). De même en TFIM $N=14$, l'ajout de `+concurrence_nn` ramène $g_0^{\text{mv}}$ de $1.133$ à **$1.011$** (à $0.011$ de Pfeuty).

---

## 5. Volet Exploratoire Oncologique : Associations Zéro-Fuite et Audits de Durcissement (`v1.1.0`)

![Validation Clinique Externe Zero-Fuite & Audit Methodologique](../results/figures/fig06_cancer_clinical_and_audit.png)

![Durcissement Scientifique TLogV v1.1.0](../results/figures/fig08_v11_hardening_audit.png)

### 5.1 Associations statistiques zéro-fuite sur étiquettes cliniques/moléculaires retenues hors analyse ($H_6$)

> **Mise en garde épistémologique stricte** : Toutes les cohortes oncologiques ci-dessous sont des échantillons transversaux observationnels. Les seuils $T_0$ identifiés reflètent des discontinuités associatives le long de covariables biologiques (génératrices d'hypothèses), et **non** des relations causales ni des critères diagnostiques cliniques.

- **UCI WDBC ($n=569$, morphométrie cellulaire)** : Les seuils aveugles médians séparent fortement les statuts bénins/malins retenus hors analyse : `mean_radius` ($T_0 = 15.22$, malignité 14,1 % vs 94,5 %, précision équilibrée **85,3 %**, OR = 105,1, $p = 6.15\times 10^{-78}$), le flux peu commun `pleomorphism_area_ratio` ($T_0 = 1.333$, malignité 15,3 % vs 88,8 %, précision équilibrée **83,0 %**, OR = 44,0, $p = 9.79\times 10^{-65}$), et `isoperimetric_quotient` ($T_0 = 0.919$, 64,1 % vs 16,0 %, **75,4 %**, $p = 7.05\times 10^{-33}$). En Couche B, `isoperimetric_quotient` confirme 7 ruptures multivariées.
- **TCGA-COADREAD ($n=343$, adénocarcinome colorectal)** : Le flux peu commun `msi_mantis_score` confirme 8/8 ruptures multivariées et fixe un seuil aveugle médian **$T_0 = 0.4396$** (cohérent avec le seuil publié MANTIS $\ge 0.40$), associé à une séparation marquée des sous-types moléculaires MSI-H vs CIN (proportion MSI-H : **0,34 %** sous $T_0$ vs **96,0 %** au-dessus, OR = 7 008, $p = 4.72\times 10^{-55}$). De même, `tmb_nonsynonymous` fixe $T_0 = \mathbf{9.37}$ mut/Mb (0,0 % vs 90,7 % MSI-H, $p = 4.16\times 10^{-54}$). Les signes empiriques du $d$ de Cohen opposent l'élévation de TMB ($d = +2.62$) à la baisse simultanée de FGA ($d = -1.56$), de l'aneuploïdie ($d = -1.71$) et du *Tumor Break Load* ($d = -0.99$), reflétant statistiquement la séparation connue entre phénotypes hypermutés (MSI-H) et instables chromosomiquement (CIN).
- **TCGA-BRCA ($n=976$, carcinome mammaire invasif)** : Deux couples atteignent le **Grade A** en Couche A : `aneuploidy_score -> fraction_genome_altered` ($T_0 = 3.0$, $d = +0.91$) et `tmb_nonsynonymous -> buffa_hypoxia_score` ($T_0 = 0.867$ mut/Mb, $d = +0.77$), seuil associé à une proportion accrue du sous-type PAM50 `BRCA_Basal` (**1,26 % $\to$ 20,9 %**, OR = 20,8, $p = 5.42\times 10^{-17}$). Les seuils sur `buffa_hypoxia_score` ($T_0 = -31.0$) et `tbl_score` ($T_0 = 99.5$) s'associent à une forte décroissance de la proportion `BRCA_LumA` (87,0 % $\to$ 40,5 %, $p = 5.07\times 10^{-29}$ ; 68,2 % $\to$ 24,0 %, $p = 3.01\times 10^{-44}$). L'association contextuelle `buffa_hypoxia_score -> tbl_score` est compatible avec la littérature mécanistique sur l'hypoxie et l'instabilité génomique, mais demeure ici une **association transversale générant une hypothèse** à tester expérimentalement.
- **TCGA-LUAD ($n=467$, adénocarcinome pulmonaire)** : Spécificité négative complète (0 Grade A/B, 0 rupture multivariée, 0/56 `p_maxT <= 0.03` en `FULL`, 2,4 % en ablation `p_maxT`, $q = 0.87$), reflétant l'absence de dichotomie discrète franche dans cette cohorte hétérogène.

---

### 5.2 Audit de Consensus Intra-Ex-Æquo ($B = 20$) sur les Axes Cliniques Quantifiés (Figure 8C)

L'évaluation systématique des **13 couples cancéreux non-nuls** (`FULL`) dont l'axe de contrôle présente `< 60 %` de valeurs uniques sous **20 permutations aléatoires intra-blocs d'ex-æquo** révèle un tri drastique et indispensable :

| Cohorte | Contrôle $\to$ Cible | Uniques (%) | Consensus Non-Nul TG-29 | Consensus `p_maxT <= 0.03` | Statut de robustesse ($\ge 80\%$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `TCGA-COADREAD` | **`aneuploidy_score -> msi_mantis_score`** | 9,3 % | **100,0 %** | **90,0 %** | **ROBUSTE (Double critère)** |
| `TCGA-COADREAD` | **`tmb_nonsynonymous -> msi_mantis_score`** | 53,1 % | 55,0 % | **95,0 %** | **ROBUSTE (`p_maxT` FWER)** |
| `TCGA-COADREAD` | **`tbl_score -> msi_mantis_score`** | 39,1 % | **90,0 %** | 15,0 % | **ROBUSTE (TG-29 marginal)** |
| `TCGA-BRCA` | **`buffa_hypoxia_score -> tbl_score`** | 5,0 % | **85,0 %** | 15,0 % | **ROBUSTE (TG-29 marginal)** |
| `TCGA-BRCA` | `aneuploidy_score -> tbl_score` | 3,6 % | 65,0 % | 15,0 % | Sensible aux ex-æquo (exclu) |
| *8 autres couples* | *COADREAD (4) & BRCA (4)* | 3,6–53,1 % | 5,0 %–45,0 % | 0,0 %–10,0 % | **Artéfacts d'ordre ex-æquo (exclus)** |

**Enseignement méthodologique majeur** : Sans consensus multi-permutations intra-ex-æquo, **9 des 13 signaux** sur axes entiers quantifiés s'effondrent dès qu'on permute les patients à valeur identique. Les 4 signaux robustes identifiés ci-dessus (`aneuploidy/tmb/tbl -> msi_mantis` en COADREAD et `buffa_hypoxia -> tbl` en BRCA) survivent au filtre sévère des 20 permutations.

---

### 5.3 Contrôle Anti-Biais de Sélection sur WDBC : 3 Flux Peu Communs Choisis vs 3 Tirages Aléatoires Réels (Figure 8B)

Pour évaluer objectivement si la performance de nos 3 flux peu communs WDBC (`mean_fractal_dimension`, `isoperimetric_quotient`, `pleomorphism_area_ratio`) relève d'une sélection informée ou d'un simple effet d'enrichissement dimensionnel, nous les avons confrontés sur les mêmes 5 flux standards à **3 tirages aléatoires uniformes indépendants** de 3 colonnes réelles inutilisées de WDBC (`RAND_DRAW_1..3`, graines 101, 202, 303) :

| Groupe ajouté aux 5 flux standards WDBC | *Enlever* TG-29 (%) | *Enlever* `p_maxT` (%) | `STD->FULL` `p_maxT` (%) | Médiane $\Delta R^2_{\text{ctx}}$ | `FULL` `p_maxT<=0.03` (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **3 Flux Peu Communs Choisis** (`FD*`, `IsoQ*`, `Pleo*`) | **23,8 %** | **18,3 %** | **25,0 %** | **$+0.1037$** | **19,6 %** |
| Tirage Aléatoire 1 (`worst_conc_pts`, `mean_conc_pts`, `worst_smooth`) | 16,7 % | 18,3 % | 15,0 % | $+0.1583$ | 14,3 % |
| Tirage Aléatoire 2 (`radius_err`, `fd_err`, `mean_perim`) | 14,3 % | 15,9 % | 20,0 % | $+0.0338$ | 17,9 % |
| Tirage Aléatoire 3 (`worst_radius`, `perim_err`, `fd_err`) | 17,5 % | 19,0 % | 15,0 % | $+0.0238$ | 14,3 % |
| **Moyenne des 3 Tirages Aléatoires** | **16,1 %** | **17,7 %** | **16,7 %** | **$+0.0720$** | **15,5 %** |
| **Test exact de Fisher (Choisis vs Pool Aléatoire)** | $p = 0.061$ (tendance) | $p = 0.894$ (parité) | — | — | — |

**Conclusion transparente** : Les 3 invariants biophysiques choisis surclassent individuellement les 3 tirages aléatoires sur le taux de basculement TG-29 (**23,8 % vs 14,3–17,5 %**, $p = 0.061$), sur `STD->FULL p_maxT` (**25,0 % vs 15–20 %**) et sur `FULL p_maxT` (**19,6 % vs 14,3–17,9 %**). Toutefois, la parité sur `p_maxT` *Enlever* (**18,3 % vs 17,7 %**, $p = 0.89$) démontre honnêtement que dans un jeu de données morphométriques fortement couplé comme WDBC, **l'essentiel du gain face au bruit nul $H_0$ (`3,57 %`) provient de l'enrichissement par des variables biologiques réelles**, nos invariants biophysiques apportant un gain directionnel modéré sans supériorité écrasante.

---

## 6. Synthèse de l'Audit Indépendant, Limites et Non-Revendications (*Non-Claims*)

Voir le rapport dédié [AUDIT_REPORT.md](AUDIT_REPORT.md) (et [AUDIT_REPORT_EN.md](AUDIT_REPORT_EN.md)). En résumé :
1. **Corrections amont documentées** : bug d'ordre statique en Couche C (jusqu'à 83,3 % de verdicts affectés sur $L=64$), graine non déterministe `hash()` remplacée par `zlib.crc32`, non-substituabilité TG-29 vs TG-4 ($\kappa \approx 0$), et accélération `cKDTree` bit-exacte (`max_abs_err = 0.0`).
2. **Limites explicites** :
   - **Non-causalité & non-diagnostic** : les analyses oncologiques sont transversales, observationnelles et génératrices d'hypothèses ; elles ne constituent ni preuve causale ni avis médical.
   - **Résolution inter-couples à $M=33$** : si `p_maxT_global` contrôle le FWER intra-couple et permet des tests d'ablation très puissants ($q_{\text{BH}} \le 0.0015$), l'identification confirmatoire couple-par-couple sous BH-FDR sur 56 paires parcimonieuses requiert $M \ge 199$ (Théorème 1).
   - **Axes unimodaux non-monotones** : tout Grade A sur susceptibilité/concurrence pivotée doit être interprété via le Théorème 2 (repliement de branche de fenêtre).
   - **Petites tailles quantiques** : $N \in \{8, 10, 12, 14\}$ fournit une vérification de cohérence interne CFT $O(N^{-4})$, et non une preuve de limite thermodynamique.

---

## 7. Reproductibilité Logicielle Multi-Plateformes, CI et Empreintes SHA-256 (`v1.1.0`)

- **Dépendances strictes vs snapshot hôte** : [requirements.txt](../requirements.txt) et [pyproject.toml](../pyproject.toml) ne déclarent que les **7 dépendances directes réellement importées** (`numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `pyarrow`, `pytest` — vérifié automatiquement par `test_zero_undeclared_dependencies_and_monolith_contract`). [requirements.lock.txt](../requirements.lock.txt) archive le `pip freeze` complet du `.venv` hôte (incluant des paquets pré-installés non importés tels que `universal-log-ts==8.0.0`, `seaborn`, `ruptures`, `openpyxl`, `jupyter`).
- **Source de vérité unique & contrainte de couplage** : `monolith_bridge.py` charge exclusivement le fichier versionné `v8.11.3` par chemin et vérifie le contrat de symboles `REQUIRED_MONOLITH_SYMBOLS` (incluant les primitives internes `_tg_*` de la `v8.11.3` scellée par SHA-256) ; le paquet hérité `universal-log-ts==8.0.0` n'est jamais importé.
- **Qualité & CI** : `.flake8` (0 avertissement), `.gitignore`, et workflow GitHub Actions multi-OS (`.github/workflows/ci.yml` sur Linux & Windows).
- **Snapshots hors-ligne** : `data/raw/` contient les JSON TCGA et le CSV brut WDBC ; toute ré-exécution est 100 % hors-ligne.
- **Commandes exactes (Linux/macOS & Windows)** :
```bash
# Linux / macOS
pip install -r requirements.txt
flake8 src/ scripts/ tests/
pytest -v tests/                  # 9/9 tests d'intégrité (< 2 s)
python scripts/run_all.py         # Pipeline complet de bout en bout
```
```powershell
# Windows (PowerShell)
.\.venv\Scripts\python.exe -m flake8 src/ scripts/ tests/
.\.venv\Scripts\python.exe -m pytest -v tests/
.\.venv\Scripts\python.exe scripts\run_all.py
```
- **Tables maîtresses scellées (`results/reproducibility_manifest.json`)** :
  - `master_layerA_rotation.csv` (728 lignes) : `c79cc670984045c34f971a3c641352e360045b330d8bb9838f0cccf652fc85ea`
  - `master_layerB_mv_ablation.csv` (1 131 lignes) : `0d6e78000fd7295b9af56d54ce5e44aa79b8d829d7841de021307e40e22049a8`
  - `master_layerC_contextual_grammar.csv` (6 526 lignes) : `220081a105b6672665847cb1a09af2f858d4ab55e8467fa44df16ac6cc784d33`
  - `master_ablation_remove_transitions.csv` (4 368 lignes) : `da632b76245d88eefa1b67a8a8aefa857436ffe9f2a98de38c07dd3eabc86861`
  - `master_ablation_remove_pmaxt_fwer.csv` (4 368 lignes) : `856ab2a61855a98b90a140be3ae28f1b8eee2dca3429f42e6ad47dae06217507`
  - `master_ablation_add_context_transitions.csv` (1 040 lignes) : `e2d36c5fdd749b895ac781c65bd806ea15f2fcbb988eed2dfbaf57d166e6dfdd`
  - `master_ablation_add_role_unlocks.csv` (390 lignes) : `4c2e4f9ea392c49941dcd35cf0c31273ee823756a3f2d37f020aecbd08635adc`

---

## 8. Extension `v1.2.0` : Refactorisation Modulaire `UNIVERSAL_LOG v8.12.0`, Compilateur Monolithe et Banc Longitudinal Réel ($M = 199$ IAAFT)

### 8.1 Architecture Modulaire en DAG Strict & Monolithe Synchronisé à la Racine

Afin de résoudre les 6 limites techniques mises au jour par l'audit de la version figée `v8.11.3` tout en préservant l'exigence opérationnelle d'un monolithe autonome exécutable en un fichier unique, le moteur a été promu en **`UNIVERSAL_LOG v8.12.0`** selon une architecture à double artefact strictement synchronisée :

1. **Source de vérité modulaire (`src/universal_log/`, 21 modules en DAG acyclique)** : `config`, `data`, `stats`, `agents`, `detection`, `estimators`, `diagnostics`, `falsification`, `levels`, `report_html`, `prediction`, `tension_grammar` (extrait proprement de `cli`), `benchmarks`, `pipeline`, `roles`, `convergence`, `calibration`, `holographic`, `sensitivity`, `regression`, `cli` (plus `__init__.py` et `__main__.py`).
2. **Compilateur déterministe (`scripts/build_monolith.py`)** : assemble les 21 modules dans l'ordre topologique exact en normalisant les fins de ligne LF et en inscrivant les empreintes SHA-256 par module dans le monolithe racine **`Universal-Log-V8-12-0-Agents-Monolith-tension-grammar.py`** (15 281 lignes totales / 14 025 lignes non vides). Le mode `--check` est exécuté en porte CI GitHub Actions pour interdire toute dérive entre le package modulaire et le monolithe racine. Le fichier historique `v8.11.3` demeure **intact et immuable** (`6d1b7b6c...`) pour la reproductibilité cryptographique des tables `TLogV v1.1.0`.

### 8.2 Validation Quantitative Comparative `v8.11.3 → v8.12.0` (`results/audit/v812_comparative_validation.json`)

Les 6 correctifs sont vérifiés numériquement par `run_v812_comparative_validation()`, `tests/test_universal_log_v812.py` (8/8 tests unitaires et de parité) et par les **118/118 auto-tests `--self-test`** (exécutés avec succès identique sur `python -m universal_log` et sur le monolithe racine `v8.12.0`) :

| Correctif `v8.12.0` | Comportement figé `v8.11.3` | Comportement vérifié `v8.12.0` | Gain / Vérification |
| :--- | :--- | :--- | :--- |
| **#1. Tri effectif des rotations Contrôle × Cible** | Copie statique de `full_verdicts` sans re-trier ; contrôle primaire exclu des cibles (`42` couples sur $K=8$) | Tri réel `argsort(kind="stable")` sur les **$K(K-1)=56$** couples dirigés, incluant le contrôle primaire en cible | **28/42 (66,7 %)** verdicts erronés corrigés sur Ising $L=64$ |
| **#2. Graine déterministe `zlib.crc32`** | `hash()` dépendant de `PYTHONHASHSEED` | `_tg_stable_seed()` via `zlib.crc32` | Identité exacte vérifiée entre `PYTHONHASHSEED=1` et `99999` |
| **#3. `cKDTree` $O(n\log n)$ dans `_tg_levina_bickel_dim`** | `squareform(pdist(...))` en $O(n^2)$ (`57,57 ms` sur BRCA $n=976$) | `scipy.spatial.cKDTree` (`6,25 ms` sur BRCA $n=976$) | **Exact au bit près (`max_abs_diff = 0,0`)**, accélération **×9,2** |
| **#4. Inférence confirmatoire `p_maxT_global` + BH-FDR** | `regime_signature` marginal (PermEn/Levina) uniquement | `confirmatory_verdict`, `p_maxT_global`, `q_bh_maxT` inter-couples et diagnostic de résolution Théorème 1 | Contrôle FWER intra-couple + FDR inter-couples natif |
| **#5a. Plancher de variance empirique-Bayes (`eta=0.10`)** | Effondrement au bord gauche sur `ising_classical_L64` (`idx=8`, $T_0=1,672$, erreur $0,597$) | Stabilisation identique sur données observées et substituts Cholesky : **`idx=39`, $T_0=2,339$ (erreur $0,070$)** | **Réduction ×8,5 de l'erreur** vs $T_c^{\text{Onsager}} = 2,2692$ sans altérer les autres systèmes |
| **#5b. Diagnostic Théorème 2 (`detect_control_folding_risk`)** | Aucune alerte sur axes unimodaux pivotés | Drapeaux explicites : `temperature`/`transverse_field` = `low` ; `susceptibility` ($c^*=1,001$), `heat_capacity` ($c^*=0,346$), `fidelity_susceptibility` ($c^*=0,063131$), `concurrence_nn` ($c^*=0,174638$) = `moderate`/`high` | Exactitude $10^{-6}$ sur la borne $c^*$ prédite |
| **#6. Consensus intra-ex-aequo ($B=20$) & `describe_limits()`** | Aucun audit de stabilité sur axes quantifiés ; `Danco` déclaré à tort comme « stub NaN » | Déclenchement automatique dès `unique_ratio < 0,60` ; `describe_limits()` rapporte **29/29 agents actifs, 0 stub** | Honnêteté contractuelle et filtrage des artefacts de tri |

### 8.3 Banc d'Essai Longitudinal Réel Multivarié (`v8.12.0`, $M = 199$ IAAFT)

Afin d'évaluer `UNIVERSAL_LOG v8.12.0` sur son domaine cible premier — les **séries temporelles longitudinales réelles multivariées** (et non plus seulement des coupes transversales) —, 3 observatoires empiriques publics majeurs (snapshots bruts archivés hors-ligne dans `data/raw/longitudinal/`) et 1 contrôle négatif longitudinal stationnaire autocorrélé apparié ont été construits selon la même règle stricte **8 flux = 5 standards + 3 peu communs**, zéro imputation, zéro fuite de métadonnées calendaires ou biologiques :

1. **`longitudinal_climate_earth_system`** ($n = 168$ trimestres complets, 1984 T3–2026 T2 ; NOAA GML $\text{CO}_2$ Mauna Loa & $\text{CH}_4$ global + NASA GISTEMP GLB/NH/SH + SILSO Taches Solaires + NOAA PSL ONI ; autocorrélation médiane $r_1 = 0,933$) — flux peu communs : `enso_oni_anomaly_c`, `nh_sh_arctic_amplification_c`, `co2_yoy_growth_ppm`.
2. **`longitudinal_eeg_neurophysiology`** ($n = 180$ fenêtres chronologiques de $0,65\text{ s}$, UCI ML #264 Emotiv 14 canaux à $128\text{ Hz}$, $r_1 = 0,701$, état oculaire `eye_closed_majority` strictement masqué en fichier compagnon) — flux peu communs : `occipital_frontal_gradient`, `interhemispheric_asym_O1_O2`, `spatial_dispersion_14ch`.
3. **`longitudinal_epi_icu_usa`** ($n = 143$ semaines consécutives complètes, 27 juil. 2020–24 avr. 2023, Our World in Data / CDC / HHS USA, $r_1 = 0,970$, dates calendaires strictement masquées) — flux peu communs : `icu_to_hosp_severity_ratio`, `case_fatality_ratio_proxy`, `log_growth_velocity`.
4. **`longitudinal_null_ar1_n150`** ($n = 150$, AR(1) multivarié stationnaire couplé par Cholesky $\phi = 0,78, \rho = 0,45$, $r_1 = 0,743$) — contrôle négatif longitudinal $H_0$ apparié en autocorrélation.

Chaque système est soumis aux 3 couches complètes de `v8.12.0` : **224** appels `analyze()` (Couche A, toutes rotations Contrôle × Cible), **348** scans multivariés `scan_multivariate_channels(eta=0.10)` sur 13 sous-ensembles d'ablation (Couche B), et **468** appels de grammaire de tension contextuelle au seuil confirmatoire intra-couple natif $\alpha = 0,03$ (hérité de `UNIVERSAL_LOG v8.9.5+` car seuil exact rendant admissible le budget rapide $M=33$ via $(M+1)\alpha = 1,02 \ge 1$, conservé constant pour la comparabilité inter-versions) avec **$M = 199$ substituts IAAFT** sur les 224 rotations complètes (`p_min = 0,005`, autorisant une FDR Benjamini-Hochberg inter-couples $q_{\text{BH}} \le 0,05$ dès 6 découvertes selon le Théorème 1) et **$M = 99$** sur les 244 ablations bidirectionnelles canoniques (`results/tables/longitudinal_v812_*.csv`, `results/audit/longitudinal_v812_summary.json`).

![Validation Comparative v8.12.0 et Banc Longitudinal Réel (M=199 IAAFT)](../results/figures/fig09_v812_longitudinal_benchmark.png)

| Système Longitudinal ($n$, $r_1$ médian) | Couche A : Grade A/B (56 rot.) | Couche A : Multi-Régime (axe temps) | Couche B : MV Confirmés (87 abl.) | Couche C ($M=199$) : $p_{\text{maxT}} \le 0,03$ | Couche C ($M=199$) : **BH-FDR $q \le 0,05$** | Ablation Retrait (`flip`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **`longitudinal_epi_icu_usa`** ($n=143, r_1=0,970$) | **7/56 (12,5 %)** (2 non repliés) | `case_fatality_ratio_proxy` : sem. 93 (**2022-05-16**) | **49/87 (56,3 %)** | **16/56 (28,6 %)** | **7/56 (12,5 %, $q_{\min}=0,040$)** | **19,0 %** (8/42) |
| **`longitudinal_climate_earth_system`** ($n=168, r_1=0,933$) | **1/56 (1,8 %)** (Grade B non replié) | `temp_anomaly_global_c` & `nh_sh_arctic_amp` : **2015 T1** | **59/87 (67,8 %)** | 2/56 (3,6 %) | 0/56 ($q_{\min}=0,560$) | 9,5 % (4/42) |
| **`longitudinal_eeg_neurophysiology`** ($n=180, r_1=0,701$) | 0/56 (0,0 %) | 0 (20 bascules rapides) | 0/87 (0,0 %) | 8/56 (14,3 %) | 0/56 ($q_{\min}=0,070$) | 4,8 % (2/42) |
| **`longitudinal_null_ar1_n150`** ($n=150, r_1=0,743$, **$H_0$**) | **0/56 (0,0 %)** | **0** | **0/87 (0,0 %)** | 5/56 (8,9 %)* | **0/56 (0,0 %, $q_{\min}=0,140$)** | 11,9 % (5/42) |

#### Constats Principaux et Limites Révélées sur Données Longitudinales Réelles (Strictement Observationnels)

1. **Spécificité rigoureuse sur bruit longitudinal fortement autocorrélé (`longitudinal_null_ar1_n150`, $\phi=0,78$)** : **0 %** de faux positifs en Couche A (`0/56` Grade A/B, `0` rupture multi-régime), **0 %** en Couche B (`0/87` ruptures multivariées Cholesky), et **0 %** sous contrôle FDR inter-couples (`0/56` à $q_{\text{BH}} \le 0,05$).
2. **Séparation aveugle d'ères épidémiologiques par les flux peu communs (`longitudinal_epi_icu_usa`)** : sans aucune date ni étiquette de variant, la rotation du flux peu commun `icu_to_hosp_severity_ratio` en axe de contrôle produit deux ruptures Grade A **non repliées (`fold=False`)** à **$T_0 = 0,171$** (vers `new_deaths_per_million`, $d=+2,81$, et `icu_patients_per_million`, $d=+2,00$). L'alignement calendaire *a posteriori* montre que $T_0 = 0,171$ sépare la période **juil. 2020–mars 2022** (ère pré-Omicron, $n=86$ semaines) de **janv. 2022–avr. 2023** (ère Omicron, $n=57$ semaines). En parallèle, le module multi-régime sur `case_fatality_ratio_proxy` détecte une rupture chronologique unique à la semaine 93 (**16 mai 2022**), et **7/56 couples survivent au contrôle BH-FDR ($q_{\text{BH}} = 0,040$)** à $M=199$ — dont 3 couples non repliés impliquant `icu_to_hosp_severity_ratio` (notamment `icu_to_hosp_severity_ratio -> week_index`, piloté par `GrassbergerProcaccia`). Simultanément, le diagnostic Théorème 2 signale immédiatement le couple replié `new_cases_per_million -> icu_patients_per_million` (`fold=True, high, near_c*=True`), évitant toute sur-interprétation d'une onde multi-pics pivotée.
3. **Correspondance historique aveugle sur le système Terre (`longitudinal_climate_earth_system`, 1984–2026)** : le module multi-régime sur l'axe chronologique `year_decimal` détecte de façon convergente une rupture unique en **2015 T1 (`2015.125`)** sur l'anomalie thermique globale NASA et sur le flux peu commun d'amplification arctique (`nh_sh_arctic_amplification_c`), cohérente temporellement avec le début du régime chaud post-2015. En rotation Contrôle × Cible, `ch4_global_ppb -> co2_mlo_ppm` produit un **Grade B `slope_break` non replié (`fold=False`)** à **$T_0 = 1763,14\text{ ppb}$**, qui correspond exactement à **1998 T2** (début documenté du plateau mondial de méthane atmosphérique 1998–2006). Fait instructif : après projection linéaire Ridge des 6 autres variables climatiques, les résidus trimestriels sont largement compatibles avec des processus linéaires gaussiens autocorrélés — d'où seulement `2/56` en Couche C ($q_{\text{BH}} = 0,56$, non significatif), illustrant l'honnêteté discriminante entre rupture de régime (Couches A/B) et non-linéarité résiduelle (Couche C).
4. **Limites révélées — EEG multi-transitions & sensibilité de bord de `Katz` sous IAAFT circulaire** :
   - Sur `longitudinal_eeg_neurophysiology`, l'enregistrement comporte **20 transitions oculaires rapides en 117 s** ; les détecteurs de rupture unique (Couches A/B) restent logiquement à `0 %` (absence d'artefact de saut unique), tandis que la Couche C ($M=199$) relève `8/56` couples intra-paires ($q_{\min}=0,070$, sous le seuil FDR $0,05$), tous marqués `fold=True` lors de la rotation d'électrodes oscillantes.
   - Sur le contrôle négatif autocorrélé `longitudinal_null_ar1_n150` ($\phi = 0,78$), le taux marginal intra-couple `p_maxT_global <= 0.03` atteint **5/56 (8,9 %)** (bien que **0/56** passe la FDR inter-couples $q \le 0,05$). L'inspection des agents pilotes révèle que les **2 seuls faux positifs à $p=0,005$ sur l'axe temporel canonique** sont tous deux pilotés par **`Katz`** — confirmant en conditions réelles le marquage `iaaft_boundary_sensitive=True` (`v8.11.2`) dû à la discontinuité de bord périodique de la FFT circulaire IAAFT sur séries fortement autocorrélées.

### 8.4 Extension `v1.3.0` / `UNIVERSAL_LOG v8.13.0` : Garde Automatique `C7` (`Katz`), Audit Apparié $M=199$ et Précisions Éditoriales

Pour résoudre le constat `C7`, **`UNIVERSAL_LOG v8.13.0`** (monolithe racine synchronisé `Universal-Log-V8-13-0-Agents-Monolith-tension-grammar.py`, **120/120** `--self-test` passés sur le package et sur le monolithe) introduit une exclusion automatique des agents sensibles aux bords IAAFT (`Katz`) dans `compute_maxT_global_pvalue()` lorsque l'autocorrélation de retard 1 observée satisfait $|\hat{\phi}_1| > 0,50$ (tout en conservant `Katz` en diagnostic descriptif Voie 2 et sur les séries faiblement autocorrélées). Un banc apparié sur les **mêmes 199 substituts IAAFT** par couple (`scripts/08_run_v813_katz_audit.py`, `results/audit/v813_katz_longitudinal_audit.json`, Figure 10) établit :

- **`longitudinal_null_ar1_n150` ($\phi = 0,78$)** : élimination à **100 % des faux positifs extrêmes au plancher $p_{\min} = 0,005$** (`2 → 0`), doublement de la marge de sécurité BH-FDR ($q_{\min} : 0,140 \to 0,280$), et remontée de la p-valeur médiane de `0,040` à `0,225` sur les 4 couples canoniques auparavant pilotés par `Katz`. Avec une transparence complète, deux résidus fortement autocorrélés présentent encore une sensibilité secondaire de bord circulaire sur `Sevcik` ($p=0,010$) et `Autocorr1` non circulaire ($p=0,025$), confirmant que l'étape théorique suivante (`v8.14`) est l'IAAFT à extrémités appariées (*endpoint-matched*, Schreiber & Schmitz 2000).
- **`longitudinal_epi_icu_usa` ($n = 143$)** : **6/56 couples** demeurent confirmés sous BH-FDR ($q_{\text{BH}} = 0,0467 \le 0,05$) avec **zéro dépendance à `Katz`** (dont les deux couples non repliés `week_index -> icu_patients_per_million` via `Sevcik` et `icu_to_hosp_severity_ratio -> week_index` via `GrassbergerProcaccia`), tandis que le couple uniquement porté par `Katz` (`week_index -> icu_to_hosp_severity_ratio`, $p : 0,005 \to 0,040$) est honnêtement rétrogradé hors BH-FDR.
- **Précision terminologique (suite à l'audit indépendant Mistral)** : les résultats méthodologiques 1 (résolution BH-FDR) et 2 (repliement de branche) sont rigoureusement formulés comme des **Propositions méthodologiques** dans le manuscrit soumissible *JOSS / arXiv* (`paper/paper.md`), l'apport original étant situé dans l'orchestration *falsification-first* (rotation, ablation, diagnostic de repliement, calibration duale) construite sur 29 estimateurs classiques.

![Audit Apparié v8.12.0 vs v8.13.0 (Garde Automatique Katz, M=199 IAAFT)](../results/figures/fig10_v813_katz_autocorr_audit.png)

---

## 9. Références Bibliographiques

1. Onsager, L. (1944). *Physical Review*, 65(3–4), 117–149.
2. Swendsen, R. H., & Wang, J.-S. (1987). *Physical Review Letters*, 58(2), 86–88.
3. Kamieniarz, G., & Blöte, H. W. J. (1993). *J. Phys. A*, 26(2), 201–212.
4. Pfeuty, P. (1970). *Annals of Physics*, 57(1), 79–90.
5. Calabrese, P., & Cardy, J. (2004). *J. Stat. Mech.*, P06002.
6. Zanardi, P., & Paunković, N. (2006). *Physical Review E*, 74(3), 031123.
7. Wootters, W. K. (1998). *Physical Review Letters*, 80(10), 2245–2248.
8. Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). *IS&T/SPIE*, 1905, 861–870.
9. Hoadley, K. A., et al. (2018). TCGA PanCancer Atlas. *Cell*, 173(2), 291–304.
10. Taylor, A. M., et al. (2018). *Cancer Cell*, 33(4), 676–689.
11. Buffa, F. M., et al. (2010). *British Journal of Cancer*, 102(2), 428–435.
12. Kautto, E. A., et al. (2017). *Oncotarget*, 8(5), 7452–7463.
13. Schreiber, T., & Schmitz, A. (2000). *Physica D*, 142(3–4), 346–382.
14. Marriott, F. H. C., & Pope, J. A. (1954). *Biometrika*, 41(3–4), 390–402.
15. Benjamini, Y., & Hochberg, Y. (1995). *JRSS-B*, 57(1), 289–300.
16. Tusher, V. G., Tibshirani, R., & Chu, G. (2001). Significance analysis of microarrays applied to the ionizing radiation response. *PNAS*, 98(9), 5116–5121.
17. Rösler, O., & Suendermann, D. (2013). A First Step towards Eye State Prediction Using EEG. *Proc. AIHLS* (UCI ML Repository #264).
18. Lan, X., Tans, P., & Thoning, K. W. (2024–2026). NOAA Global Monitoring Laboratory ($\text{CO}_2$ Mauna Loa & Global $\text{CH}_4$); NASA GISS Surface Temperature Analysis (GISTEMP v4); WDC-SILSO Sunspot Index v2.0; Mathieu, E., et al. (2020–2024), Our World in Data COVID-19 Clinical Surveillance.
