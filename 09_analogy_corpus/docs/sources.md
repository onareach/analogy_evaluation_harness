# Sources of the analogy corpus

The corpus builders read eight files from four publishers, and one tokenizer file to count lengths. None is distributed here. `fetch_sources.py` fetches each from its publisher at the commit the study obtained it (2026-12-04), and accepts a file only if its SHA-256 equals the recorded one.

The licence column gives what each publisher's own documents state, as read on 2026-12-04. It is not legal advice.

## The files

Paths are relative to `09_analogy_corpus/data/raw/`. The checksums are in `docs/retained_source_files.sha256`.

| # | File | Publisher and pinned commit |
|---|---|---|
| 1 | `analogykb/Same_Relation_ConceptNet.json` | GitHub `siyuyuan/analogykb` @ `81d6db5ab9caed41e723b47993f3e6daa051104f`, inside `AnalogyKB.zip` |
| 2 | `analogykb/Same_Relation_Wikidata.json` | The same archive |
| 3 | `analogykb/Analogous_Relation_Wikidata.json` | The same archive |
| 4 | `ekar_english/train.json` | Hugging Face dataset `jiangjiechen/ekar_english` @ `a4aa3ae597a4308ef79cd34138a2ddeba611ed51` |
| 5 | `story_analogy/huggingface_JoeyCheng_story_analogy/StoryAnalogy.csv` | Hugging Face dataset `JoeyCheng/story_analogy` @ `d70152d3847927e15a2e741ee0c6839fcfc4cc89` |
| 6 | `story_analogy/github_loginaway_StoryAnalogy/src/data/storyanalogy_multiple_choice.json` | GitHub `loginaway/StoryAnalogy` @ `32ddf0e560d2d52af55e3c43bba6ee5aebdbefc3` |
| 7 | `parallelparc/github_orensul_ParallelPARC/datasets/gold_test_set/gold_set_analogies_w_challenging_distractors_w_randoms.csv` | GitHub `orensul/ParallelPARC` @ `5b88971a6ce1ba120e8bc6f78f2b2c8d623dc622` |
| 8 | `parallelparc/github_orensul_ParallelPARC/datasets/silver_training_set/silver_set_analogies_w_challenging_distractors_w_random.csv` | The same repository |

`fetch_sources.py` also keeps the archive `analogykb/AnalogyKB.zip`, from which files 1 to 3 are unpacked. File 6 is read only to keep its stories out of the corpus.

The tokenizer file is `tokenizer.json` of Hugging Face model `google/flan-t5-large` @ `0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a`, stored at `data/exports/training_source_audit/story_analogy/tokenizer/flan-t5-large.tokenizer.json`, the path the builders' configuration names. Its checksum is in `config/training_corpus_v1.toml`.

## Publishers, citations and licences

| Source | Citation | Stated licence | Notes |
|---|---|---|---|
| AnalogyKB | Yuan et al. (2024), *ANALOGYKB: Unlocking Analogical Reasoning of Language Models with A Million-scale Knowledge Base*, ACL 2024. <https://aclanthology.org/2024.acl-long.68> | **None stated.** No licence file, and the README names none | Drawn by its authors from ConceptNet (CC BY-SA 4.0) and Wikidata (CC0). Without a licence, redistribution of the files or of a corpus derived from them is not licensed |
| StoryAnalogy | Jiayang et al. (2023), EMNLP 2023. <https://aclanthology.org/2023.emnlp-main.706> | MIT, on both hosts | Its stories draw on ROCStories and ProPara; the authors' right to license that text is not documented |
| ProPara-Logy (ParallelPARC) | Sultan et al. (2024), NAACL 2024. <https://aclanthology.org/2024.naacl-long.329> | MIT (the repository) | No separate licence is named for the data. ProPara, from which the topics come, is Apache-2.0 |
| E-KAR, training split | Chen et al. (2022), Findings of ACL 2022 | AFL-3.0, by the dataset card's header | |
| FLAN-T5-large tokenizer | Chung et al. (2022), *Scaling Instruction-Finetuned Language Models* | Apache-2.0 (model card) | Used only to count tokens |

## The complete checksum list

`docs/retained_source_files.sha256` lists 139 files: every file the study retained from these four sources and from the benchmark repositories, not only the eight above. The study's audit of the sources read the complete set. The list is published whole so that anyone who obtains the complete repositories at the commits above can check them. It holds file names and checksums only.
