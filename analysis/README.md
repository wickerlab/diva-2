# Journal des Conclusions — Révision DIVA-2 / DIVA-X

Ce dossier centralise les scripts d'analyse, figures et conclusions expérimentales produits au fil des chantiers du plan d'action ([TODO.md](file:///home/gabri/internship/diva-2/TODO.md)).

## Index des chantiers
- **Chantier 1** — Diagnostic & audit sur les artefacts existants : [chantier_1_diagnostic.md](file:///home/gabri/internship/diva-2/analysis/chantier_1_diagnostic.md) *(Terminé)*
- **Chantier 2** — Benchmarks de baselines & ablation des C-Measures : [chantier_2_baselines.md](file:///home/gabri/internship/diva-2/analysis/chantier_2_baselines.md) *(Terminé)*
- **Chantier 3** — Validation sur attaques exactes & cross-backbone vision *(À venir)*
- **Chantier 4** — Bruit naturel (SLN) & faibles taux de contamination (1%–5%) *(À venir)*

---

## Synthèse exécutive des conclusions

### Chantier 1 (Diagnostic 5%, Zero-Day/OOD & Efficacité des attaques)
1. **Chute à `5%` (`0.629 ± 0.045` sur 10 seeds)** : principalement causée par `Label_Flip` sur données **tabulaires** (`alfa_svm` `0.164` Synthetic / `0.290` OpenML ; `random_flip_svm` `0.156` / `0.314`) et par 3 attaques vision peu séparables (`learning_to_confuse` `0.407`, `metapoison` `0.422`, `witches_brew` `0.493`).
2. **Échec Zero-Day `ALFA SVM` (`0.520` LOAO, `26.3%` multiclasse)** : `random_flip_svm` (seul survivant de `Label_Flip`) détruit l'homogénéité des arbres (`leaves_homo.sd +11.80`, L2 = `19.21`), alors qu'`alfa_svm` agit subtilement près de la frontière SVM (`L2 = 4.64` tabulaire, `28.9%` rejetés en `clean`, `23.7%` en `OOD`).
3. **Échec Zero-Day `Feature Collision` (`0.00%` intra-famille)** : 100% tabulaire alors que les 5 autres attaques `Clean_Label` sont 100% vision ; sa signature C-Measures reproduit quasi exactement celle de `Family_SVM` (`72.8%` classé en `Family_SVM`).
4. **Échec LOFO Vision (`0.096–0.211`)** : les modalités `Vision`, `OpenML` et `Synthetic` forment des îlots géométriques disjoints en t-SNE ; exclure `Clean_Label` retire la quasi-totalité des attaques de features sur l'îlot Vision.
5. **Audit attaques & ASR** : `metapoison` est dégénéré sur `59.4%` de ses CSV (`148/249` identiques au `clean`, `0.00%` acc drop réel) et `acc_drop_cache.json` contient des entrées obsolètes (`31.7%` affiché sur des fichiers identiques, `0%` sur `feature_collision`). En mesure directe, `Feature Collision` atteint **`44%–95%` d'ASR** et `BadNets` **`43%–72%` d'ASR** malgré de faibles drops d'accuracy globale, et `BadNets` s'avère *dirty-label* (`16.9%` label flips).

### Chantier 2 (Baselines A–E & Ablation des C-Measures)
1. **Baseline A (`SimpleStats + TabPFN`)** : `AUC = 0.7804 ± 0.0279` vs **`0.8892 ± 0.0252`** avec les 72 C-Measures (**+10.9 pts**), et `LOAO = 0.2425` vs **`0.6429`** (**+40.0 pts**). Les C-Measures sont indispensables.
2. **Baseline B (Classifieurs alternatifs sur 72 C-Measures)** : `TabPFN` bat tous les compétiteurs en AUC (`0.8892` vs `0.8667` `HistGB`, `0.8652` `LightGBM`, `0.8617` `RF`, `0.8396` `MLP`, `0.7925` `LogReg`) et en accuracy/LOAO à rétention propre calibrée (~80%), avec un coût d'inférence nettement supérieur (`~59s` vs `4 ms` pour `HistGB`).
3. **Baseline C (One-Class sans poison)** : plafonne à `0.584–0.646` d'AUC (`LOF` meilleur à `0.6455`), prouvant que la supervision sur la MetaDB empoisonnée est indispensable.
4. **Baselines D & E (DIVA v1 & Référence propre)** : DIVA v1 (`Ridge`/`SVR Gap`) échoue (`AUC = 0.369–0.440`) car l'empoisonnement dégrade les C-Measures et fait sous-estimer l'accuracy propre attendue (gap négatif). DIVA-X (`0.8625` AUC sur ce sous-échantillon) bat également la référence propre `30%` calibrée par permutations (`Ref_JointMMD_Z` `AUC = 0.6689`) tout en restant *clean-agnostic*.
5. **Ablation & Importance** : `Complexity` (34 cols, `0.8717` AUC) porte l'essentiel du signal devant `Landmarking` (14 cols, `0.8277`) et `Model-Based` (24 cols, `0.8005`) ; la combinaison complète `All-72` atteint le meilleur compromis (`0.8892` AUC), dominée par `l3.mean`, `nodes_per_inst`, `linear_discr.sd`, `one_nn.mean/sd` et `naive_bayes.sd`.
